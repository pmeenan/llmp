// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3.8's QSA at any depth (llmp_ops.h llmp.qsa.pool, .topk and
// .attn): llmpalooza's own kernels, none of
// them GGML's arithmetic bit for bit, each deterministic (no atomics on
// floats, every sum in a fixed order), so a run repeats bit for bit.
//
// - The pool writes each block's key once, when the block completes, as
//   llmp.qsa.prep computes a pooled key.
// - The selection scores every complete block against the token's
//   indexer heads (generic scalar scores; the 128-by-4 shape retains its
//   vector and BF16 tensor-core recipes), into one order-preserving key
//   a block, then
//   selects the width best cells with a byte-wise radix select over tiles
//   of kQsaTopKTile blocks, ties to the lower cell, and the tiles'
//   candidates once more (TensorFold #93's technique, written for llmpalooza).
// - The attention gathers each token's kept cells, 16 at a time, and runs
//   its KV head's query heads over them as one m16n8k16 tile (llama.cpp
//   #28770's gather, one token a warp).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <utility>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/imrope_section.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"

namespace llmp::kernels::ggml {
namespace {

constexpr unsigned kFull = 0xffffffffU;

__device__ __forceinline__ float WarpSum(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(kFull, x, offset, 32);
  }
  return x;
}

// A float's bits in an unsigned order that is the floats' (-inf lowest).
__device__ __forceinline__ std::uint32_t OrderKey(float f) {
  const std::uint32_t b = __float_as_uint(f);
  return (b & 0x80000000U) != 0 ? ~b : (b | 0x80000000U);
}

// The key of a token's own incomplete block (always kept: build_qsa_top_k's
// 1e9 bias), and of a block the token cannot see (never counted).
constexpr std::uint32_t kOwnBlock = 0xffffffffU;
constexpr std::uint32_t kHiddenBlock = 0U;

// The visible cells of block `b` for a token at `pos`: every cell of a
// complete block, the cells up to the token of its own, none later.
__device__ __forceinline__ std::uint32_t Visible(int b, int pos, int ratio) {
  const std::int64_t v =
      static_cast<std::int64_t>(pos) + 1 - (static_cast<std::int64_t>(b) * ratio);
  return v <= 0 ? 0U
                : (v >= ratio ? static_cast<std::uint32_t>(ratio) : static_cast<std::uint32_t>(v));
}

// The key a block's summed score gives, for a token at `pos`.
__device__ __forceinline__ std::uint32_t BlockKey(int b, int pos, int ratio, float score) {
  const int own = (pos + 1) / ratio;
  if (b < own) {
    return OrderKey(score);
  }
  return b == own && (pos + 1) % ratio != 0 ? kOwnBlock : kHiddenBlock;
}

__device__ __forceinline__ float Relu(float x) { return x > 0.0f ? x : 0.0f; }

// ---- PTX: asynchronous copies, matrix loads and products (sm_80 on).

__device__ __forceinline__ void CopyAsync16(void* shared, const void* global, bool valid) {
  const auto to = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  const int bytes = valid ? 16 : 0;  // 0: the 16 bytes are zeroed, nothing read
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(to), "l"(global),
               "r"(bytes));
}
__device__ __forceinline__ void CopyCommit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int kPending>
__device__ __forceinline__ void CopyWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
}

__device__ __forceinline__ void Ldmatrix4(std::uint32_t (&r)[4], const void* shared) {
  const auto at = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(at));
}
__device__ __forceinline__ void Ldmatrix4Trans(std::uint32_t (&r)[4], const void* shared) {
  const auto at = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(at));
}

// d += a · b, m16n8k16, F32 sums.
__device__ __forceinline__ void MmaF16(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                       std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void MmaBf16(float (&d)[4], const std::uint32_t (&a)[4],
                                        std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint32_t PackHalf2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

// ---------------------------------------------------------------- pool

constexpr int kPoolSlots = 16;  // d / 32, at most

// A warp a block the chunk completes: its raw keys summed in cell order and
// scaled by 1 / ratio (the reference form's adds and scale), then
// llmp.qsa.prep's norm and rotation at the block's first position, in
// BF16. Blocks past the positions' range, the cache or the table write
// nothing.
__global__ void __launch_bounds__(32)
    QsaPoolKernel(const float* __restrict__ raw, std::int64_t raw_row, int cells,
                  __nv_bfloat16* __restrict__ blocks, int n_blocks,
                  const float* __restrict__ weight, const std::int32_t* __restrict__ positions,
                  const std::int32_t* __restrict__ block_positions, int block_pos_stride,
                  bool block_pos_windowed, int t, int d, int ratio, float eps, float theta_scale,
                  std::uint32_t sections) {
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  const int lane = static_cast<int>(threadIdx.x);
  const int first = positions[0];
  const int last = positions[t - 1];
  if (first < 0 || last < first) {
    return;
  }
  const int first_block = first / ratio;
  const int local_b = static_cast<int>(blockIdx.x);
  const int b = first_block + local_b;
  const int pos_idx = block_pos_windowed ? local_b : b;
  const std::int64_t end = static_cast<std::int64_t>(last) + 1;
  if (b >= end / ratio || b >= n_blocks || pos_idx < 0 || pos_idx >= block_pos_stride ||
      (static_cast<std::int64_t>(b) + 1) * ratio > static_cast<std::int64_t>(cells)) {
    return;
  }
  const int slots = d / 32;
  const float inverse = 1.0f / static_cast<float>(ratio);
  const float* src = raw + (static_cast<std::int64_t>(b) * ratio * raw_row);
  float v[kPoolSlots];
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kPoolSlots; ++j) {
    v[j] = 0.0f;
    if (j < slots) {
      const int i = (32 * j) + lane;
      float s = src[i];
      for (int k = 1; k < ratio; ++k) {
        s += src[(k * raw_row) + i];
      }
      v[j] = s * inverse;
    }
    sum = fmaf(v[j], v[j], sum);
  }
  const float s = rsqrtf(fmaf(WarpSum(sum), 1.0f / static_cast<float>(d), eps));
#pragma unroll
  for (int j = 0; j < kPoolSlots; ++j) {
    if (j < slots) {
      v[j] = (v[j] * s) * weight[(32 * j) + lane];
    }
  }
  const int rot_pos = block_positions[(static_cast<std::int64_t>(ImropeSection(lane, sections)) *
                                       block_pos_stride) +
                                      pos_idx];
  const float theta = static_cast<float>(rot_pos) * powf(theta_scale, static_cast<float>(lane));
  const float c = cosf(theta);
  const float sn = sinf(theta);
  const float x0 = v[0];
  const float x1 = v[1];
  v[0] = (x0 * c) - (x1 * sn);
  v[1] = (x0 * sn) + (x1 * c);
  __nv_bfloat16* dst = blocks + (static_cast<std::int64_t>(b) * d);
#pragma unroll
  for (int j = 0; j < kPoolSlots; ++j) {
    if (j < slots) {
      dst[(32 * j) + lane] = __float2bfloat16_rn(v[j]);
    }
  }
}

struct QsaOwnerPoolStoreEntry {
  const float* values;
  const void* ids;
  float* raw_cache;
  __nv_bfloat16* blocks_cache;
  const std::int32_t* positions;
  const std::int32_t* block_positions;
  std::int64_t values_row;
  std::int64_t raw_row;
  int t;
  int cells;
  int cache_rows;
  int n_blocks;
  int block_pos_stride;
  bool ids_i32;
  bool block_pos_windowed;
};

struct QsaOwnersPoolStoreArgs {
  QsaOwnerPoolStoreEntry entries[kQsaOwnersPoolStoreMax];
  const float* weight;
  int d;
  int ratio;
  float eps;
  float theta_scale;
  std::uint32_t sections;
};
static_assert(sizeof(QsaOwnersPoolStoreArgs) <= 4096);

// Batched multi-owner 1-row raw-key cache store fused with completed-block
// QsaPoolKernel: one warp per owner writes its 1-row F32 raw key into
// raw_cache[dst_row] and, when that position completes a ratio-cell block,
// immediately pools, norms, rotates and writes the BF16 block key in place.
// Each lane writes and reads the same column indices (32 * j + lane), so CUDA
// per-thread memory order preserves bit-for-bit identity with k_set_rows +
// QsaPoolKernel with zero barriers or scratch.
__global__ void __launch_bounds__(32)
    QsaOwnersPoolStoreKernel(const __grid_constant__ QsaOwnersPoolStoreArgs args) {
  ggml_cuda_pdl_sync();
  const unsigned owner = blockIdx.x;
  const int lane = static_cast<int>(threadIdx.x);
  const int d = args.d;
  float* __restrict__ raw_cache = args.entries[owner].raw_cache;
  const std::int64_t raw_row = args.entries[owner].raw_row;
  const int t = args.entries[owner].t;
  {
    const float* __restrict__ values = args.entries[owner].values;
    const void* __restrict__ ids = args.entries[owner].ids;
    const std::int64_t values_row = args.entries[owner].values_row;
    const auto cache_rows = static_cast<std::int64_t>(args.entries[owner].cache_rows);
    for (int r = 0; r < t; ++r) {
      const std::int64_t dst_row =
          args.entries[owner].ids_i32
              ? static_cast<std::int64_t>(static_cast<const std::int32_t*>(ids)[r])
              : static_cast<const std::int64_t*>(ids)[r];
      if (dst_row >= 0 && dst_row < cache_rows) {
        float* store_dst = raw_cache + (dst_row * raw_row);
        const float* src_r = values + (static_cast<std::int64_t>(r) * values_row);
        for (int i = lane; i < d; i += 32) {
          store_dst[i] = src_r[i];
        }
      }
    }
  }

  const int first = args.entries[owner].positions[0];
  const int last = args.entries[owner].positions[t - 1];
  if (first < 0 || last < first) {
    ggml_cuda_pdl_lc();
    return;
  }
  const int ratio = args.ratio;
  const int b = first / ratio;
  const std::int64_t end = static_cast<std::int64_t>(last) + 1;
  const int cells = args.entries[owner].cells;
  const int n_blocks = args.entries[owner].n_blocks;
  const int block_pos_stride = args.entries[owner].block_pos_stride;
  const int pos_idx = args.entries[owner].block_pos_windowed ? 0 : b;
  if (b >= end / ratio || b >= n_blocks || pos_idx < 0 || pos_idx >= block_pos_stride ||
      (static_cast<std::int64_t>(b) + 1) * ratio > static_cast<std::int64_t>(cells)) {
    ggml_cuda_pdl_lc();
    return;
  }
  const int slots = d / 32;
  const int rot_pos =
      args.entries[owner]
          .block_positions[(static_cast<std::int64_t>(ImropeSection(lane, args.sections)) *
                            block_pos_stride) +
                           pos_idx];
  const float theta =
      static_cast<float>(rot_pos) * powf(args.theta_scale, static_cast<float>(lane));
  const float c = cosf(theta);
  const float sn = sinf(theta);
  const float inverse = 1.0f / static_cast<float>(ratio);
  const float* src = raw_cache + (static_cast<std::int64_t>(b) * ratio * raw_row);
  float v[kPoolSlots];
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kPoolSlots; ++j) {
    v[j] = 0.0f;
    if (j < slots) {
      const int i = (32 * j) + lane;
      float s = src[i];
      for (int k = 1; k < ratio; ++k) {
        s += src[(k * raw_row) + i];
      }
      v[j] = s * inverse;
    }
    sum = fmaf(v[j], v[j], sum);
  }
  const float s = rsqrtf(fmaf(WarpSum(sum), 1.0f / static_cast<float>(d), args.eps));
  const float* __restrict__ weight = args.weight;
#pragma unroll
  for (int j = 0; j < kPoolSlots; ++j) {
    if (j < slots) {
      v[j] = (v[j] * s) * weight[(32 * j) + lane];
    }
  }
  const float x0 = v[0];
  const float x1 = v[1];
  v[0] = (x0 * c) - (x1 * sn);
  v[1] = (x0 * sn) + (x1 * c);
  __nv_bfloat16* dst = args.entries[owner].blocks_cache + (static_cast<std::int64_t>(b) * d);
#pragma unroll
  for (int j = 0; j < kPoolSlots; ++j) {
    if (j < slots) {
      dst[(32 * j) + lane] = __float2bfloat16_rn(v[j]);
    }
  }
  ggml_cuda_pdl_lc();
}

// A streaming reduction uses no head-sized register array or dynamic shared
// memory. Rereading a mean preserves the primitive's cell addition order and
// avoids allocating a temporary whose lifetime would cross graph capture.
struct QsaHeadRead {
  const float* values;
  __device__ float operator()(std::int64_t i) const { return values[i]; }
};
struct QsaMeanRead {
  const float* values;
  std::int64_t row;
  int ratio;
  __device__ float operator()(std::int64_t i) const {
    float sum = values[i];
    for (int k = 1; k < ratio; ++k) sum += values[static_cast<std::int64_t>(k) * row + i];
    return sum * (1.0F / static_cast<float>(ratio));
  }
};

__device__ void QsaWrite(float* out, std::int64_t i, float x) { out[i] = x; }
__device__ void QsaWrite(__nv_bfloat16* out, std::int64_t i, float x) {
  out[i] = __float2bfloat16_rn(x);
}

// `pos(pair)`: the position a rotated pair turns by.
template <class Read, class Out, class Pos>
__device__ void QsaNormalizeRotate(Read read, const float* weight, Out* out, int d, Pos pos,
                                   QsaStreamingParams p) {
  const int lane = static_cast<int>(threadIdx.x);
  // Every F32 square is exact in F64, and even INT32_MAX maximum finite
  // F32 squares fit. At most 2^26 additions per lane give gamma < 7.5e-9;
  // the five warp additions do not materially increase that bound. An
  // unbroken F32 sum instead loses small tails and eventually saturates.
  // Pool means retain their ordered F32 arithmetic, including overflow.
  double sum = 0.0;
  for (std::int64_t i = lane; i < d; i += 32) {
    const double x = static_cast<double>(read(i));
    sum = fma(x, x, sum);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(kFull, sum, offset, 32);
  // Round once before the existing F32 weighting/rotation. Finite inputs
  // no longer overflow merely while forming their RMS; output arithmetic
  // and nonfinite inputs keep the ordinary floating-point behavior.
  const float norm =
      static_cast<float>(1.0 / sqrt(sum / static_cast<double>(d) + static_cast<double>(p.eps)));
  const std::int64_t half = p.dims / 2;
  for (std::int64_t i = lane; i < d; i += 32) {
    const float x = (read(i) * norm) * weight[i];
    if (i < p.offset || i >= static_cast<std::int64_t>(p.offset) + p.dims) {
      QsaWrite(out, i, x);
      continue;
    }
    const std::int64_t relative = i - p.offset;
    const bool upper = relative >= half;
    const std::int64_t pair = upper ? relative - half : relative;
    const std::int64_t mate = upper ? i - half : i + half;
    const float y = (read(mate) * norm) * weight[mate];
    const float theta =
        (static_cast<float>(pos(pair)) * powf(p.theta_scale, static_cast<float>(pair))) *
        p.frequency_scale;
    const float c = cosf(theta) * p.attention;
    const float sn = sinf(theta) * p.attention;
    QsaWrite(out, i, upper ? y * sn + x * c : x * c - y * sn);
  }
}

// Positions I32 [4 · rows], section-major: a pair turns by its IMROPE
// section's (p.sections; 0 every pair the first section's).
__global__ void __launch_bounds__(32)
    QsaPrepStreamingKernel(const float* x, const float* weight, const std::int32_t* positions,
                           float* out, int d, int heads, std::int64_t row, std::int64_t rows,
                           QsaStreamingParams p) {
  const std::int64_t g = blockIdx.x;
  const std::int64_t t = g / heads;
  const std::int64_t h = g % heads;
  const auto pos = [&](std::int64_t pair) -> std::int64_t {
    return positions[(ImropeSection(pair, p.sections) * rows) + t];
  };
  QsaNormalizeRotate(QsaHeadRead{x + t * row + h * p.step}, weight, out + g * d, d, pos, p);
}

__global__ void __launch_bounds__(32)
    QsaPoolStreamingKernel(const float* raw, std::int64_t row, int cells, __nv_bfloat16* blocks,
                           int n_blocks, const float* weight, const std::int32_t* positions,
                           const std::int32_t* block_positions, int block_pos_stride,
                           bool block_pos_windowed, int t, int d, QsaStreamingParams p) {
  const std::int64_t first = positions[0], last = positions[t - 1];
  if (first < 0 || last < first) return;
  const std::int64_t local_b = static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t b = (first / p.step) + local_b;
  const std::int64_t pos_idx = block_pos_windowed ? local_b : b;
  if (b >= (last + 1) / p.step || b >= n_blocks || pos_idx < 0 || pos_idx >= block_pos_stride ||
      (b + 1) * p.step > cells)
    return;
  const auto pos = [&](std::int64_t pair) -> std::int64_t {
    return block_positions[(static_cast<std::int64_t>(ImropeSection(pair, p.sections)) *
                            block_pos_stride) +
                           pos_idx];
  };
  QsaNormalizeRotate(QsaMeanRead{raw + b * p.step * row, row, static_cast<int>(p.step)}, weight,
                     blocks + b * d, d, pos, p);
}

// ---------------------------------------------------------------- scores

constexpr int kQueryValues = static_cast<int>(kQsaIndexDim * kQsaIndexHeads);  // a token's

// The queries in BF16, an element a thread.
__global__ void QsaQueryBf16Kernel(const float* __restrict__ q, __nv_bfloat16* __restrict__ out,
                                   std::int64_t n) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i < n) {
    out[i] = __float2bfloat16_rn(q[i]);
  }
}

// Generic indexer: one thread owns a (token, block) score. Scalar loads
// admit any positive dimension, including tails; no dimension-sized local
// arrays or shared-memory allocation. BF16 products accumulate in F32 in
// dimension order, then relu heads in head order, as the vector recipe does.
__global__ void QsaScoreGenericKernel(const __nv_bfloat16* __restrict__ q,
                                      const __nv_bfloat16* __restrict__ blocks,
                                      const std::int32_t* __restrict__ positions,
                                      std::uint32_t* __restrict__ keys, int n_blocks, int d,
                                      int heads, int ratio) {
  const int b =
      static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (b >= n_blocks) return;
  const auto r = static_cast<std::int64_t>(blockIdx.y);
  const auto* key = blocks + static_cast<std::int64_t>(b) * d;
  float score = 0.0F;
  for (int h = 0; h < heads; ++h) {
    const auto* query = q + (r * heads + h) * d;
    float dot = 0.0F;
    for (int i = 0; i < d; ++i)
      dot = fmaf(__bfloat162float(query[i]), __bfloat162float(key[i]), dot);
    score += Relu(dot);
  }
  keys[r * n_blocks + b] = BlockKey(b, positions[r], ratio, score);
}

// Up to kQsaTopKVecRows tokens: a thread a block, its key read once for
// every token (their F32 queries rounded to BF16 on load into shared memory
// as floats, eliminating the separate QsaQueryBf16Kernel launch), each head's
// sum in dimension order, the heads' relu scores summed in head order.
// Specialized for kFixedRows = 1, 2, 4 to avoid allocating 64 accumulator
// registers when scoring 1..4 decode rows.
constexpr int kVecThreads = 128;
constexpr int kVecThreadsSmall = 64;
template <int kFixedRows, int kThreads = kVecThreads>
__global__ void __launch_bounds__(kThreads)
    QsaScoreVecKernel(const float* __restrict__ q, const __nv_bfloat16* __restrict__ blocks,
                      const std::int32_t* __restrict__ positions, std::uint32_t* __restrict__ keys,
                      int n_blocks, int t, int ratio) {
  ggml_cuda_pdl_sync();
  constexpr int kRows = kFixedRows > 0 ? kFixedRows : static_cast<int>(kQsaTopKVecRows);
  const int rows = kFixedRows > 0 ? kFixedRows : t;
  extern __shared__ float query[];  // [rows][4][128]
  for (int i = static_cast<int>(threadIdx.x); i < rows * kQueryValues; i += kThreads) {
    query[i] = __bfloat162float(__float2bfloat16_rn(q[i]));
  }
  __syncthreads();
  ggml_cuda_pdl_lc();
  const int b = (static_cast<int>(blockIdx.x) * kThreads) + static_cast<int>(threadIdx.x);
  if (b >= n_blocks) {
    return;
  }
  float acc[kRows][kQsaIndexHeads];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int h = 0; h < kQsaIndexHeads; ++h) {
      acc[r][h] = 0.0f;
    }
  }
  const auto* row =
      reinterpret_cast<const uint4*>(blocks + (static_cast<std::int64_t>(b) * kQsaIndexDim));
  for (int c = 0; c < static_cast<int>(kQsaIndexDim) / 8; ++c) {
    const uint4 raw = row[c];
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float k[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(pairs[i]);
      k[2 * i] = f.x;
      k[(2 * i) + 1] = f.y;
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (kFixedRows > 0 || r < rows) {
#pragma unroll
        for (int h = 0; h < kQsaIndexHeads; ++h) {
          const float* qh = query + (((r * kQsaIndexHeads) + h) * kQsaIndexDim) + (c * 8);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[r][h] = fmaf(qh[i], k[i], acc[r][h]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    if (kFixedRows > 0 || r < rows) {
      float s = Relu(acc[r][0]);
#pragma unroll
      for (int h = 1; h < kQsaIndexHeads; ++h) {
        s += Relu(acc[r][h]);
      }
      keys[(static_cast<std::int64_t>(r) * n_blocks) + b] = BlockKey(b, positions[r], ratio, s);
    }
  }
}

// Past kQsaTopKVecRows tokens: a block of 4 warps holds 128 block keys, a
// warp's 32 in registers (the product's B operand), and streams its tokens
// through in tiles of 16 (A: their 64 heads, head-major, so that a thread
// holds one token's four heads), double-buffered; BF16 products with F32
// sums. Blocks no token of a tile sees completely are not multiplied.
constexpr int kScoreStride = static_cast<int>(kQsaIndexDim) + 8;  // BF16 a shared row
constexpr int kScoreBlocks = 128;
constexpr int kScoreTokens = 16;
constexpr int kScoreSteps = static_cast<int>(kQsaIndexDim) / 16;
constexpr std::size_t kScoreShared =
    static_cast<std::size_t>(kScoreBlocks) * kScoreStride * sizeof(__nv_bfloat16);
static_assert(kScoreShared >= 2 * 64 * kScoreStride * sizeof(__nv_bfloat16));

__global__ void __launch_bounds__(128)
    QsaScoreMmaKernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ blocks,
                      const std::int32_t* __restrict__ positions, std::uint32_t* __restrict__ keys,
                      int n_blocks, int t, int ratio, int tokens_per_block) {
  ggml_cuda_pdl_sync();
  extern __shared__ __align__(16) __nv_bfloat16 staged[];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int g = lane / 4;
  const int tig = lane % 4;
  const int nb0 = static_cast<int>(blockIdx.x) * kScoreBlocks;
  const int r_begin = static_cast<int>(blockIdx.y) * tokens_per_block;
  const int r_end = min(t, r_begin + tokens_per_block);
  if (r_begin >= r_end) {
    ggml_cuda_pdl_lc();
    return;
  }
  for (int i = tid; i < kScoreBlocks * 16; i += 128) {
    const int b = nb0 + (i / 16);
    const bool valid = b < n_blocks;
    CopyAsync16(
        staged + ((i / 16) * kScoreStride) + ((i % 16) * 8),
        valid ? blocks + (static_cast<std::int64_t>(b) * kQsaIndexDim) + ((i % 16) * 8) : blocks,
        valid);
  }
  CopyCommit();
  CopyWait<0>();
  __syncthreads();
  // The warp's 32 blocks (4 n-tiles), each k-step's fragments.
  std::uint32_t bf[kScoreSteps][4][2];
#pragma unroll
  for (int kk = 0; kk < kScoreSteps; ++kk) {
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      std::uint32_t x[4];
      Ldmatrix4(x, staged +
                       (((warp * 32) + (np * 16) + (lane % 8) + ((lane / 16) * 8)) * kScoreStride) +
                       (kk * 16) + (((lane / 8) % 2) * 8));
      bf[kk][2 * np][0] = x[0];
      bf[kk][2 * np][1] = x[1];
      bf[kk][(2 * np) + 1][0] = x[2];
      bf[kk][(2 * np) + 1][1] = x[3];
    }
  }
  __syncthreads();  // the staging holds the token tiles from here
  __nv_bfloat16* tiles[2] = {staged, staged + (64 * kScoreStride)};
  const auto load = [&](int r0, __nv_bfloat16* into) {
    for (int i = tid; i < 64 * 16; i += 128) {
      const int row = i / 16;  // head · 16 + token
      const int r = r0 + (row % 16);
      const bool valid = r < r_end;
      CopyAsync16(into + (row * kScoreStride) + ((i % 16) * 8),
                  valid ? q +
                              (((static_cast<std::int64_t>(r) * kQsaIndexHeads) + (row / 16)) *
                               kQsaIndexDim) +
                              ((i % 16) * 8)
                        : q,
                  valid);
    }
    CopyCommit();
  };
  const int wb0 = nb0 + (warp * 32);  // the warp's first block
  int stage = 0;
  load(r_begin, tiles[0]);
  for (int r0 = r_begin; r0 < r_end; r0 += kScoreTokens) {
    const bool more = r0 + kScoreTokens < r_end;
    if (more) {
      load(r0 + kScoreTokens, tiles[stage ^ 1]);
      CopyWait<1>();
    } else {
      CopyWait<0>();
    }
    __syncthreads();
    const __nv_bfloat16* a = tiles[stage];
    float acc[kQsaIndexHeads][4][4];
#pragma unroll
    for (int h = 0; h < kQsaIndexHeads; ++h) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          acc[h][nt][e] = 0.0f;
        }
      }
    }
    // The tile's last token sees the most blocks.
    const int last = min(r0 + kScoreTokens, r_end) - 1;
    if (wb0 < (positions[last] + 1) / ratio) {
#pragma unroll
      for (int kk = 0; kk < kScoreSteps; ++kk) {
#pragma unroll
        for (int h = 0; h < kQsaIndexHeads; ++h) {
          std::uint32_t af[4];
          Ldmatrix4(af, a + (((h * 16) + (lane % 8) + (((lane / 8) % 2) * 8)) * kScoreStride) +
                            (kk * 16) + ((lane / 16) * 8));
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            MmaBf16(acc[h][nt], af, bf[kk][nt][0], bf[kk][nt][1]);
          }
        }
      }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {  // tokens g and g + 8
      const int r = r0 + g + (8 * e);
      if (r >= r_end) {
        continue;
      }
      const int pos = positions[r];
      std::uint32_t* out = keys + (static_cast<std::int64_t>(r) * n_blocks);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int b = wb0 + (nt * 8) + (2 * tig) + j;
          if (b >= n_blocks) {
            continue;
          }
          float s = Relu(acc[0][nt][(2 * e) + j]);
#pragma unroll
          for (int h = 1; h < kQsaIndexHeads; ++h) {
            s += Relu(acc[h][nt][(2 * e) + j]);
          }
          out[b] = BlockKey(b, pos, ratio, s);
        }
      }
    }
    __syncthreads();  // before the next load writes this tile's buffer
    stage ^= 1;
  }
  ggml_cuda_pdl_lc();
}

// ---------------------------------------------------------------- selection

// A block of 256 threads selects a token's tile (or its candidates): each
// thread owns a run of consecutive blocks, which the emission's scans need
// in block order. Keys sit in shared memory with a word of padding every
// 32, so a thread's run and a warp's lanes at one step read distinct banks.
// Each warp counts into a histogram of its own, a thread adding once per
// run of equal digits: the keys crowd a few digits (scores of a binade
// share their high bytes), and adds to one address serialize.
constexpr int kSelectThreads = 256;
constexpr int kSelectWarps = kSelectThreads / 32;
constexpr int kTileItems = static_cast<int>(kQsaTopKTile) / kSelectThreads;  // 32
static_assert(kTileItems * kSelectThreads == kQsaTopKTile);

__device__ __forceinline__ int Padded(int i) { return i + (i >> 5); }
constexpr int kTileWords = static_cast<int>(kQsaTopKTile + (kQsaTopKTile >> 5) + 1);

struct SelectShared {
  std::uint32_t hist[kSelectWarps][256];  // each warp's; the sums in hist[0]
  std::uint32_t warp[kSelectWarps];
  std::uint32_t chosen[2];
};

// An exclusive scan of one value a thread over the block, in thread order;
// `total` the sum.
__device__ std::uint32_t BlockScan(std::uint32_t v, SelectShared& s, std::uint32_t& total) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const int warp = tid / 32;
  std::uint32_t x = v;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const std::uint32_t y = __shfl_up_sync(kFull, x, offset);
    if (lane >= offset) {
      x += y;
    }
  }
  if (lane == 31) {
    s.warp[warp] = x;
  }
  __syncthreads();
  std::uint32_t before = 0;
  total = 0;
#pragma unroll
  for (int w = 0; w < kSelectWarps; ++w) {
    before += w < warp ? s.warp[w] : 0U;
    total += s.warp[w];
  }
  __syncthreads();
  return (x - v) + before;
}

// The width-th best visible cell's key among `n` blocks (keys through
// `key`, each block's visible cells its weight), by four byte-wise passes:
// the key K and how many cells of key K are kept (all of them, and the key
// 0, when fewer than `want` cells are visible). Each pass's digit is the
// highest whose cells, with those of the digits above, reach what remains.
template <int kItems, typename Key, typename Weight>
__device__ void RadixSelect(const Key& key, const Weight& weight, int n, std::uint32_t want,
                            SelectShared& s, std::uint32_t& prefix, std::uint32_t& remaining) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int base = tid * kItems;
  prefix = 0;
  remaining = want;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int b = lane; b < 256; b += 32) {
      s.hist[warp][b] = 0;
    }
    __syncwarp();
    std::uint32_t last = 0;
    std::uint32_t run = 0;
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      const int i = base + j;
      if (i >= n) {
        break;
      }
      const std::uint32_t w = weight(i);
      const std::uint32_t k = key(i);
      if (w == 0 || (shift != 24 && (k >> (static_cast<unsigned>(shift) + 8U)) != prefix)) {
        continue;
      }
      const std::uint32_t bin = (k >> static_cast<unsigned>(shift)) & 255U;
      if (run != 0 && bin != last) {
        atomicAdd(&s.hist[warp][last], run);
        run = 0;
      }
      last = bin;
      run += w;
    }
    if (run != 0) {
      atomicAdd(&s.hist[warp][last], run);
    }
    __syncthreads();
    // The warps' counts summed (integers: in any order the same).
    for (int b = tid; b < 256; b += kSelectThreads) {
      std::uint32_t sum = 0;
#pragma unroll
      for (int w = 0; w < kSelectWarps; ++w) {
        sum += s.hist[w][b];
      }
      s.hist[0][b] = sum;
    }
    __syncthreads();
    if (warp == 0) {
      // Lane L holds digits 255 - 8L down to 248 - 8L.
      std::uint32_t mine = 0;
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        mine += s.hist[0][255 - (8 * lane) - d];
      }
      std::uint32_t upto = mine;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const std::uint32_t y = __shfl_up_sync(kFull, upto, offset);
        if (lane >= offset) {
          upto += y;
        }
      }
      const std::uint32_t reach = __ballot_sync(kFull, upto >= remaining);
      if (reach == 0) {
        // Fewer cells than wanted: every visible cell (digit 0).
        if (lane == 31) {
          s.chosen[0] = prefix << 8U;
          s.chosen[1] = remaining - (upto - s.hist[0][0]);
        }
      } else if (lane == __ffs(static_cast<int>(reach)) - 1) {
        std::uint32_t above = upto - mine;
        int digit = 255 - (8 * lane);
        for (int d = 0; d < 8; ++d, --digit) {
          if (digit == 0 || above + s.hist[0][digit] >= remaining) {
            break;
          }
          above += s.hist[0][digit];
        }
        s.chosen[0] = (prefix << 8U) | static_cast<std::uint32_t>(digit);
        s.chosen[1] = remaining - above;
      }
    }
    __syncthreads();
    prefix = s.chosen[0];
    remaining = s.chosen[1];
    __syncthreads();
  }
}

// Each block's kept cells, in block order: every visible cell of a block
// above K, of K's blocks the first `remaining` cells in cell order. A
// thread's kItems consecutive blocks; kept[] and the scans' offsets out.
template <int kItems, typename Key, typename Weight>
__device__ void Kept(const Key& key, const Weight& weight, int n, std::uint32_t prefix,
                     std::uint32_t remaining, SelectShared& s, std::uint32_t (&kept)[kItems],
                     std::uint32_t& cells_before, std::uint32_t& cells_total,
                     std::uint32_t& blocks_before, std::uint32_t& blocks_total) {
  const int base = static_cast<int>(threadIdx.x) * kItems;
  std::uint32_t equal = 0;
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const int i = base + j;
    if (i < n && key(i) == prefix) {
      equal += weight(i);
    }
  }
  std::uint32_t total = 0;
  std::uint32_t equal_before = BlockScan(equal, s, total);
  std::uint32_t cells = 0;
  std::uint32_t blocks = 0;
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const int i = base + j;
    kept[j] = 0;
    if (i >= n) {
      continue;
    }
    const std::uint32_t w = weight(i);
    const std::uint32_t k = key(i);
    if (w == 0) {
      continue;
    }
    if (k > prefix) {
      kept[j] = w;
    } else if (k == prefix) {
      const std::uint32_t left = equal_before < remaining ? remaining - equal_before : 0U;
      kept[j] = min(w, left);
      equal_before += w;
    }
    cells += kept[j];
    blocks += kept[j] != 0 ? 1U : 0U;
  }
  cells_before = BlockScan(cells, s, cells_total);
  blocks_before = BlockScan(blocks, s, blocks_total);
}

// A token's kept cells, ascending, then -1 to the row's end.
template <int kItems, typename Block>
__device__ void WriteCells(const std::uint32_t (&kept)[kItems], const Block& block,
                           std::uint32_t before, std::uint32_t total, int ratio,
                           std::int32_t* __restrict__ out, int row) {
  const int base = static_cast<int>(threadIdx.x) * kItems;
  std::uint32_t at = before;
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    for (std::uint32_t c = 0; c < kept[j]; ++c) {
      if (at < static_cast<std::uint32_t>(row)) {
        out[at] = (block(base + j) * ratio) + static_cast<int>(c);
      }
      ++at;
    }
  }
  for (int i = static_cast<int>(min(total, static_cast<std::uint32_t>(row))) +
               static_cast<int>(threadIdx.x);
       i < row; i += kSelectThreads) {
    out[i] = -1;
  }
}

// Fast single-tile selector for n_blocks <= 2048: distributes 8 blocks per
// thread across all 8 warps (instead of 32 blocks on only 2 warps) and holds
// each thread's keys and weights in registers, avoiding shared-memory key reads
// and cutting per-warp histogram atomic contention 4x.
constexpr int kSmallSelectItems = 8;
constexpr int kSmallSelectMaxBlocks = kSelectThreads * kSmallSelectItems;  // 2048

__global__ void __launch_bounds__(kSelectThreads)
    QsaSelectSmallKernel(const std::uint32_t* __restrict__ keys,
                         const std::int32_t* __restrict__ positions, std::int32_t* __restrict__ out,
                         int n_blocks, int width, int ratio, int row) {
  ggml_cuda_pdl_sync();
  __shared__ SelectShared s;
  const int r = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int base = tid * kSmallSelectItems;
  const int pos = positions[r];
  const std::uint32_t* src = keys + (static_cast<std::int64_t>(r) * n_blocks);
  std::uint32_t reg_key[kSmallSelectItems];
  std::uint32_t reg_w[kSmallSelectItems];
#pragma unroll
  for (int j = 0; j < kSmallSelectItems; ++j) {
    const int i = base + j;
    if (i < n_blocks) {
      reg_key[j] = src[i];
      reg_w[j] = Visible(i, pos, ratio);
    } else {
      reg_key[j] = 0U;
      reg_w[j] = 0U;
    }
  }
  ggml_cuda_pdl_lc();
  const auto at = [&](int i) { return reg_key[i - base]; };
  const auto weight = [&](int i) { return reg_w[i - base]; };
  std::uint32_t prefix = 0;
  std::uint32_t remaining = 0;
  RadixSelect<kSmallSelectItems>(at, weight, n_blocks, static_cast<std::uint32_t>(width), s, prefix,
                                 remaining);
  std::uint32_t kept[kSmallSelectItems];
  std::uint32_t cells_before = 0;
  std::uint32_t cells_total = 0;
  std::uint32_t blocks_before = 0;
  std::uint32_t blocks_total = 0;
  Kept(at, weight, n_blocks, prefix, remaining, s, kept, cells_before, cells_total, blocks_before,
       blocks_total);
  WriteCells(
      kept, [](int i) { return i; }, cells_before, cells_total, ratio,
      out + (static_cast<std::int64_t>(r) * row), row);
}

// A token's tile of blocks (a block of threads each): its keys into shared
// memory, the radix select, then either the token's cells (one tile) or the
// tile's candidates (key, block) in block order.
template <bool kFinal>
__global__ void __launch_bounds__(kSelectThreads)
    QsaSelectTileKernel(const std::uint32_t* __restrict__ keys,
                        const std::int32_t* __restrict__ positions, std::int32_t* __restrict__ out,
                        uint2* __restrict__ pairs, std::uint32_t* __restrict__ counts, int n_blocks,
                        int width, int ratio, int row, int candidates) {
  ggml_cuda_pdl_sync();
  __shared__ std::uint32_t key[kTileWords];
  __shared__ SelectShared s;
  const int tile = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  const int tiles = static_cast<int>(gridDim.x);
  const int b0 = tile * static_cast<int>(kQsaTopKTile);
  const int n = min(static_cast<int>(kQsaTopKTile), n_blocks - b0);
  const int pos = positions[r];
  const std::uint32_t* src = keys + (static_cast<std::int64_t>(r) * n_blocks) + b0;
  for (int i = static_cast<int>(threadIdx.x); i < n; i += kSelectThreads) {
    key[Padded(i)] = src[i];
  }
  __syncthreads();
  ggml_cuda_pdl_lc();
  const auto at = [&](int i) { return key[Padded(i)]; };
  const auto weight = [&](int i) { return Visible(b0 + i, pos, ratio); };
  std::uint32_t prefix = 0;
  std::uint32_t remaining = 0;
  RadixSelect<kTileItems>(at, weight, n, static_cast<std::uint32_t>(width), s, prefix, remaining);
  std::uint32_t kept[kTileItems];
  std::uint32_t cells_before = 0;
  std::uint32_t cells_total = 0;
  std::uint32_t blocks_before = 0;
  std::uint32_t blocks_total = 0;
  Kept(at, weight, n, prefix, remaining, s, kept, cells_before, cells_total, blocks_before,
       blocks_total);
  if constexpr (kFinal) {
    WriteCells(
        kept, [&](int i) { return b0 + i; }, cells_before, cells_total, ratio,
        out + (static_cast<std::int64_t>(r) * row), row);
  } else {
    uint2* dst = pairs + (((static_cast<std::int64_t>(r) * tiles) + tile) * candidates);
    const int base = static_cast<int>(threadIdx.x) * kTileItems;
    std::uint32_t slot = blocks_before;
#pragma unroll
    for (int j = 0; j < kTileItems; ++j) {
      if (kept[j] != 0) {
        if (slot < static_cast<std::uint32_t>(candidates)) {
          dst[slot] = make_uint2(at(base + j), static_cast<std::uint32_t>(b0 + base + j));
        }
        ++slot;
      }
    }
    if (threadIdx.x == 0) {
      counts[(static_cast<std::int64_t>(r) * tiles) + tile] =
          min(blocks_total, static_cast<std::uint32_t>(candidates));
    }
  }
}

// Streaming single-CTA radix selector for long contexts (n_blocks > kQsaTopKTile):
// uses only SelectShared (~8.2 KiB SMEM -> 6 CTAs/SM), streams keys from global/L2
// in contiguous per-thread block runs across 4 byte-wise passes, and writes kept
// cells directly in ascending block order without tile-merge scratch traffic.
__global__ void __launch_bounds__(kSelectThreads)
    QsaSelectStreamKernel(const std::uint32_t* __restrict__ keys,
                          const std::int32_t* __restrict__ positions,
                          std::int32_t* __restrict__ out, int n_blocks, int width, int ratio,
                          int row) {
  ggml_cuda_pdl_sync();
  __shared__ SelectShared s;
  const int r = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int pos = positions[r];
  const std::uint32_t* src = keys + (static_cast<std::int64_t>(r) * n_blocks);
  const int per_thread = (n_blocks + kSelectThreads - 1) / kSelectThreads;
  const int base = tid * per_thread;
  const int end = min(n_blocks, base + per_thread);
  ggml_cuda_pdl_lc();

  std::uint32_t prefix = 0U;
  std::uint32_t remaining = static_cast<std::uint32_t>(width);
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int b = lane; b < 256; b += 32) {
      s.hist[warp][b] = 0U;
    }
    __syncwarp();
    std::uint32_t last = 0U;
    std::uint32_t run = 0U;
    for (int i = base; i < end; ++i) {
      const std::uint32_t w = Visible(i, pos, ratio);
      if (w == 0U) {
        continue;
      }
      const std::uint32_t k = __ldg(src + i);
      if (shift != 24 && (k >> (static_cast<unsigned>(shift) + 8U)) != prefix) {
        continue;
      }
      const std::uint32_t bin = (k >> static_cast<unsigned>(shift)) & 255U;
      if (run != 0U && bin != last) {
        atomicAdd(&s.hist[warp][last], run);
        run = 0U;
      }
      last = bin;
      run += w;
    }
    if (run != 0U) {
      atomicAdd(&s.hist[warp][last], run);
    }
    __syncthreads();
    for (int b = tid; b < 256; b += kSelectThreads) {
      std::uint32_t sum = 0U;
#pragma unroll
      for (int w = 0; w < kSelectWarps; ++w) {
        sum += s.hist[w][b];
      }
      s.hist[0][b] = sum;
    }
    __syncthreads();
    if (warp == 0) {
      std::uint32_t mine = 0U;
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        mine += s.hist[0][255 - (8 * lane) - d];
      }
      std::uint32_t upto = mine;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const std::uint32_t y = __shfl_up_sync(kFull, upto, offset);
        if (lane >= offset) {
          upto += y;
        }
      }
      const std::uint32_t reach = __ballot_sync(kFull, upto >= remaining);
      if (reach == 0U) {
        if (lane == 31) {
          s.chosen[0] = prefix << 8U;
          s.chosen[1] = remaining - (upto - s.hist[0][0]);
        }
      } else if (lane == __ffs(static_cast<int>(reach)) - 1) {
        std::uint32_t above = upto - mine;
        int digit = 255 - (8 * lane);
        for (int d = 0; d < 8; ++d, --digit) {
          if (digit == 0 || above + s.hist[0][digit] >= remaining) {
            break;
          }
          above += s.hist[0][digit];
        }
        s.chosen[0] = (prefix << 8U) | static_cast<std::uint32_t>(digit);
        s.chosen[1] = remaining - above;
      }
    }
    __syncthreads();
    prefix = s.chosen[0];
    remaining = s.chosen[1];
    __syncthreads();
  }

  std::uint32_t equal = 0U;
  for (int i = base; i < end; ++i) {
    const std::uint32_t w = Visible(i, pos, ratio);
    if (w != 0U && __ldg(src + i) == prefix) {
      equal += w;
    }
  }
  std::uint32_t total_eq = 0U;
  std::uint32_t equal_before = BlockScan(equal, s, total_eq);

  std::uint32_t eq_cur = equal_before;
  std::uint32_t cells = 0U;
  for (int i = base; i < end; ++i) {
    const std::uint32_t w = Visible(i, pos, ratio);
    if (w == 0U) continue;
    const std::uint32_t k = __ldg(src + i);
    if (k > prefix) {
      cells += w;
    } else if (k == prefix) {
      const std::uint32_t left = eq_cur < remaining ? remaining - eq_cur : 0U;
      cells += min(w, left);
      eq_cur += w;
    }
  }
  std::uint32_t cells_total = 0U;
  std::uint32_t at = BlockScan(cells, s, cells_total);
  std::int32_t* dst = out + (static_cast<std::int64_t>(r) * row);
  eq_cur = equal_before;
  for (int i = base; i < end; ++i) {
    const std::uint32_t w = Visible(i, pos, ratio);
    if (w == 0U) continue;
    const std::uint32_t k = __ldg(src + i);
    std::uint32_t keep = 0U;
    if (k > prefix) {
      keep = w;
    } else if (k == prefix) {
      const std::uint32_t left = eq_cur < remaining ? remaining - eq_cur : 0U;
      keep = min(w, left);
      eq_cur += w;
    }
    for (std::uint32_t c = 0; c < keep; ++c) {
      if (at < static_cast<std::uint32_t>(row)) {
        dst[at] = (i * ratio) + static_cast<int>(c);
      }
      ++at;
    }
  }
  for (int i = static_cast<int>(min(cells_total, static_cast<std::uint32_t>(row))) + tid; i < row;
       i += kSelectThreads) {
    dst[i] = -1;
  }
}

// ---------------------------------------------------------------- attention

constexpr int kGather = 16;
constexpr int kHead = static_cast<int>(kQsaAttnHead);
constexpr int kAttnStride = kHead;  // halves a shared row: 512 bytes (XOR-swizzled)
constexpr int kHeadSteps = kHead / 16;
constexpr int kAttnWarps = 2;
constexpr int kHalfSteps = kHeadSteps / kAttnWarps;  // 8
constexpr std::size_t kAttnScoreBytes =
    static_cast<std::size_t>(kAttnWarps) * 32 * 8 * sizeof(float);  // 2048 B
constexpr std::size_t kAttnShared =
    (static_cast<std::size_t>(2) * kGather * kAttnStride * sizeof(__half)) + kAttnScoreBytes;
// 4-token packed prefill kernel (group <= 8, shares == 1): 4 warps = 2 token-pairs
// x 2 D-halves, sharing a single 16-row cp.async gather of K and V into SMEM
// (16 KiB K+V + 4 KiB sbuf + 1 KiB idx_cache = 21.5 KiB -> 4 CTAs/SM = 16 warps/SM)
// with block-accelerated online 4-way sorted merge in SMEM (~2.5-3x fewer L2 reads).
constexpr int kPrefillPackWarps = 4;
constexpr std::size_t kPrefillPackShared =
    (static_cast<std::size_t>(2) * kGather * kAttnStride * sizeof(__half)) +
    (2 * kAttnScoreBytes);  // 20,480 B dynamic SMEM

__device__ __forceinline__ int SwizzleCol8(int row, int col8) { return col8 ^ (row & 7); }

enum class QsaKvMode { kF16, kQ8_0, kFp8 };

__device__ __forceinline__ std::uint32_t PackHalf2Raw(__half2_raw h) {
  return static_cast<std::uint32_t>(h.x) | (static_cast<std::uint32_t>(h.y) << 16);
}

template <QsaKvMode kMode, bool kGroupLe8>
__global__ void __launch_bounds__(64)
    QsaAttnKernel(const float* __restrict__ q, const char* __restrict__ k,
                  const char* __restrict__ v, std::int64_t kv_row_bytes, int cells,
                  const std::int32_t* __restrict__ idx, int row, float* __restrict__ out,
                  float* __restrict__ partial, int heads, int kv_heads, int shares, float scale) {
  ggml_cuda_pdl_sync();
  extern __shared__ __align__(16) __half gathered[];
  __half* kbuf = gathered;
  __half* vbuf = gathered + (kGather * kAttnStride);
  auto* sbuf = reinterpret_cast<float*>(vbuf + (kGather * kAttnStride));
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;
  int r = 0;
  int kh = 0;
  int share = 0;
  int item = 0;
  if (shares == 1) {
    r = static_cast<int>(blockIdx.x);
    kh = static_cast<int>(blockIdx.y);
    share = 0;
    item = (r * kv_heads) + kh;
  } else {
    item = static_cast<int>(blockIdx.x);
    share = item % shares;
    kh = (item / shares) % kv_heads;
    r = item / (shares * kv_heads);
  }
  const int group = heads / kv_heads;
  const int gathers = row / kGather;
  const int per = (gathers + shares - 1) / shares;
  const int c0 = share * per;
  const int c1 = min(gathers, c0 + per);
  const std::int32_t* list = idx + (static_cast<std::int64_t>(r) * row);

  const int col_base = warp * (kHead / 2);
  const float* qrow =
      q +
      (((static_cast<std::int64_t>(r) * heads) + (static_cast<std::int64_t>(kh) * group)) * kHead);
  const auto qpair = [&](int h, int col) -> std::uint32_t {
    if (h >= group) {
      return 0U;
    }
    const float2 x = __ldg(reinterpret_cast<const float2*>(qrow + (h * kHead) + col));
    return PackHalf2(x.x * scale, x.y * scale);
  };
  std::uint32_t qa[kHalfSteps][4];
#pragma unroll
  for (int kk = 0; kk < kHalfSteps; ++kk) {
    const int col = col_base + (kk * 16) + (2 * tig);
    qa[kk][0] = qpair(g, col);
    qa[kk][1] = kGroupLe8 ? 0U : qpair(g + 8, col);
    qa[kk][2] = qpair(g, col + 8);
    qa[kk][3] = kGroupLe8 ? 0U : qpair(g + 8, col + 8);
  }
  constexpr int kWarpOutTiles = (kHead / 2) / 8;  // 16
  float o[kWarpOutTiles][4];
#pragma unroll
  for (int nt = 0; nt < kWarpOutTiles; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      o[nt][e] = 0.0f;
    }
  }
  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float l0 = 0.0f;
  float l1 = 0.0f;
  constexpr bool kAsyncF16 = (kMode == QsaKvMode::kF16);
  const std::int64_t head_offset = static_cast<std::int64_t>(kh) * kHead;
  const auto gather = [&](int c, __half* buf, const char* base) {
    const int mine = lane < kGather ? list[(c * kGather) + lane] : -1;
#pragma unroll
    for (int i = warp; i < kGather; i += kAttnWarps) {
      const int cell = __shfl_sync(kFull, mine, i);
      const bool valid = cell >= 0 && cell < cells;
      if constexpr (kMode == QsaKvMode::kQ8_0) {
        uint4 packed{0, 0, 0, 0};
        if (valid) {
          const auto* b = reinterpret_cast<const block_q8_0*>(
                              base + (static_cast<std::int64_t>(cell) * kv_row_bytes)) +
                          (kh * (kHead / 32)) + (lane / 4);
          const float d = __half2float(b->d);
          const int8_t* qs = b->qs + ((lane % 4) * 8);
          packed.x = PackHalf2(static_cast<float>(qs[0]) * d, static_cast<float>(qs[1]) * d);
          packed.y = PackHalf2(static_cast<float>(qs[2]) * d, static_cast<float>(qs[3]) * d);
          packed.z = PackHalf2(static_cast<float>(qs[4]) * d, static_cast<float>(qs[5]) * d);
          packed.w = PackHalf2(static_cast<float>(qs[6]) * d, static_cast<float>(qs[7]) * d);
        }
        *reinterpret_cast<uint4*>(buf + (i * kAttnStride) + (SwizzleCol8(i, lane) * 8)) = packed;
      } else if constexpr (kMode == QsaKvMode::kFp8) {
        uint4 packed{0, 0, 0, 0};
        if (valid) {
          const uint2 raw = *reinterpret_cast<const uint2*>(
              base + (static_cast<std::int64_t>(cell) * kv_row_bytes) + head_offset + (lane * 8));
          packed.x = PackHalf2Raw(
              __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(raw.x), __NV_E4M3));
          packed.y = PackHalf2Raw(
              __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(raw.x >> 16), __NV_E4M3));
          packed.z = PackHalf2Raw(
              __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(raw.y), __NV_E4M3));
          packed.w = PackHalf2Raw(
              __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(raw.y >> 16), __NV_E4M3));
        }
        *reinterpret_cast<uint4*>(buf + (i * kAttnStride) + (SwizzleCol8(i, lane) * 8)) = packed;
      } else {
        const auto* base_f16 = reinterpret_cast<const __half*>(base);
        CopyAsync16(buf + (i * kAttnStride) + (SwizzleCol8(i, lane) * 8),
                    valid ? reinterpret_cast<const __half*>(
                                base + (static_cast<std::int64_t>(cell) * kv_row_bytes)) +
                                head_offset + (lane * 8)
                          : base_f16,
                    valid);
      }
    }
    if constexpr (kAsyncF16) {
      CopyCommit();
    }
  };
  if (c0 < c1) {
    gather(c0, kbuf, k);
    gather(c0, vbuf, v);
  }
  for (int c = c0; c < c1; ++c) {
    const int mine = lane < kGather ? list[(c * kGather) + lane] : -1;
    if (__shfl_sync(kFull, mine, 0) < 0) {
      break;
    }
    const bool more = c + 1 < c1 && list[(c + 1) * kGather] >= 0;
    if constexpr (kAsyncF16) {
      CopyWait<1>();
    }
    __syncthreads();
    float sc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        sc[nt][e] = 0.0f;
      }
    }
#pragma unroll
    for (int kk = 0; kk < kHalfSteps; ++kk) {
      std::uint32_t b[4];
      const int row_k = (lane % 8) + ((lane / 16) * 8);
      const int col8_k = (col_base / 8) + (kk * 2) + ((lane / 8) % 2);
      Ldmatrix4(b, kbuf + (row_k * kAttnStride) + (SwizzleCol8(row_k, col8_k) * 8));
      MmaF16(sc[0], qa[kk], b[0], b[1]);
      MmaF16(sc[1], qa[kk], b[2], b[3]);
    }
    float* my_sc = sbuf + (((warp * 32) + lane) * 8);
    my_sc[0] = sc[0][0];
    my_sc[1] = sc[0][1];
    my_sc[4] = sc[1][0];
    my_sc[5] = sc[1][1];
    if constexpr (!kGroupLe8) {
      my_sc[2] = sc[0][2];
      my_sc[3] = sc[0][3];
      my_sc[6] = sc[1][2];
      my_sc[7] = sc[1][3];
    }
    __syncthreads();
    if (more) {
      gather(c + 1, kbuf, k);
    }
    const float* sc0 = sbuf + (lane * 8);
    const float* sc1 = sbuf + ((32 + lane) * 8);
    sc[0][0] = sc0[0] + sc1[0];
    sc[0][1] = sc0[1] + sc1[1];
    sc[1][0] = sc0[4] + sc1[4];
    sc[1][1] = sc0[5] + sc1[5];
    if constexpr (!kGroupLe8) {
      sc[0][2] = sc0[2] + sc1[2];
      sc[0][3] = sc0[3] + sc1[3];
      sc[1][2] = sc0[6] + sc1[6];
      sc[1][3] = sc0[7] + sc1[7];
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int cell = __shfl_sync(kFull, mine, (nt * 8) + (2 * tig) + j);
        if (cell < 0 || cell >= cells) {
          sc[nt][j] = -INFINITY;
          if constexpr (!kGroupLe8) {
            sc[nt][2 + j] = -INFINITY;
          }
        }
      }
    }
    float x0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
    x0 = fmaxf(x0, __shfl_xor_sync(kFull, x0, 1));
    x0 = fmaxf(x0, __shfl_xor_sync(kFull, x0, 2));
    const float n0 = fmaxf(m0, x0);
    const float a0 = n0 == -INFINITY ? 1.0f : __expf(m0 - n0);
    float n1 = -INFINITY;
    float a1 = 1.0f;
    if constexpr (!kGroupLe8) {
      float x1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
      x1 = fmaxf(x1, __shfl_xor_sync(kFull, x1, 1));
      x1 = fmaxf(x1, __shfl_xor_sync(kFull, x1, 2));
      n1 = fmaxf(m1, x1);
      a1 = n1 == -INFINITY ? 1.0f : __expf(m1 - n1);
    }
    float p[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      p[nt][0] = n0 == -INFINITY ? 0.0f : __expf(sc[nt][0] - n0);
      p[nt][1] = n0 == -INFINITY ? 0.0f : __expf(sc[nt][1] - n0);
      if constexpr (!kGroupLe8) {
        p[nt][2] = n1 == -INFINITY ? 0.0f : __expf(sc[nt][2] - n1);
        p[nt][3] = n1 == -INFINITY ? 0.0f : __expf(sc[nt][3] - n1);
      } else {
        p[nt][2] = 0.0f;
        p[nt][3] = 0.0f;
      }
    }
    float s0 = (p[0][0] + p[0][1]) + (p[1][0] + p[1][1]);
    s0 += __shfl_xor_sync(kFull, s0, 1);
    s0 += __shfl_xor_sync(kFull, s0, 2);
    l0 = (l0 * a0) + s0;
    m0 = n0;
    if constexpr (!kGroupLe8) {
      float s1 = (p[0][2] + p[0][3]) + (p[1][2] + p[1][3]);
      s1 += __shfl_xor_sync(kFull, s1, 1);
      s1 += __shfl_xor_sync(kFull, s1, 2);
      l1 = (l1 * a1) + s1;
      m1 = n1;
    }
#pragma unroll
    for (int nt = 0; nt < kWarpOutTiles; ++nt) {
      o[nt][0] *= a0;
      o[nt][1] *= a0;
      if constexpr (!kGroupLe8) {
        o[nt][2] *= a1;
        o[nt][3] *= a1;
      }
    }
    const std::uint32_t pa[4] = {PackHalf2(p[0][0], p[0][1]), PackHalf2(p[0][2], p[0][3]),
                                 PackHalf2(p[1][0], p[1][1]), PackHalf2(p[1][2], p[1][3])};
    if constexpr (kAsyncF16) {
      if (more) {
        CopyWait<1>();
      } else {
        CopyWait<0>();
      }
    }
    __syncthreads();
#pragma unroll
    for (int np = 0; np < kHalfSteps; ++np) {
      std::uint32_t b[4];
      const int row_v = (lane % 8) + (((lane / 8) % 2) * 8);
      const int col8_v = (col_base / 8) + (np * 2) + (lane / 16);
      Ldmatrix4Trans(b, vbuf + (row_v * kAttnStride) + (SwizzleCol8(row_v, col8_v) * 8));
      MmaF16(o[2 * np], pa, b[0], b[1]);
      MmaF16(o[(2 * np) + 1], pa, b[2], b[3]);
    }
    __syncthreads();
    if (more) {
      gather(c + 1, vbuf, v);
    }
  }
  if constexpr (kAsyncF16) {
    CopyWait<0>();
  }
  ggml_cuda_pdl_lc();
  if (shares == 1) {
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    const float i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    float* dst =
        out + (((static_cast<std::int64_t>(r) * heads) + (static_cast<std::int64_t>(kh) * group)) *
               kHead);
#pragma unroll
    for (int nt = 0; nt < kWarpOutTiles; ++nt) {
      const int col = col_base + (nt * 8) + (2 * tig);
      if (g < group) {
        *reinterpret_cast<float2*>(dst + (g * kHead) + col) =
            make_float2(o[nt][0] * i0, o[nt][1] * i0);
      }
      if constexpr (!kGroupLe8) {
        if (g + 8 < group) {
          *reinterpret_cast<float2*>(dst + ((g + 8) * kHead) + col) =
              make_float2(o[nt][2] * i1, o[nt][3] * i1);
        }
      }
    }
    return;
  }
  float* part = partial + (static_cast<std::int64_t>(item) * group * (2 + kHead));
  if (warp == 0 && tig == 0) {
    if (g < group) {
      part[g] = m0;
      part[group + g] = l0;
    }
    if constexpr (!kGroupLe8) {
      if (g + 8 < group) {
        part[g + 8] = m1;
        part[group + g + 8] = l1;
      }
    }
  }
  float* rows = part + (2 * group);
#pragma unroll
  for (int nt = 0; nt < kWarpOutTiles; ++nt) {
    const int col = col_base + (nt * 8) + (2 * tig);
    if (g < group) {
      *reinterpret_cast<float2*>(rows + (g * kHead) + col) = make_float2(o[nt][0], o[nt][1]);
    }
    if constexpr (!kGroupLe8) {
      if (g + 8 < group) {
        *reinterpret_cast<float2*>(rows + ((g + 8) * kHead) + col) =
            make_float2(o[nt][2], o[nt][3]);
      }
    }
  }
}

// 4-token packed prefill QSA attention (group <= 8, shares == 1, t >= 4):
// packs 2 consecutive tokens into the 16 rows of each m16n8k16 MMA tile (100% TC
// utilization, 2x fewer MMAs) and shares a single 16-row cooperative KV gather
// across 4 consecutive tokens via a block-accelerated online 4-way sorted merge in
// SMEM (0 global scratch, ~2.5-3x fewer L2 KV reads). Falls back cleanly within
// the CTA if any token's index list is unsorted (e.g. shuffled unit test fixtures).
template <QsaKvMode kMode>
__global__ void __launch_bounds__(128, 4)
    QsaAttnPrefill4Kernel(const float* __restrict__ q, const char* __restrict__ k,
                          const char* __restrict__ v, std::int64_t kv_row_bytes, int cells,
                          const std::int32_t* __restrict__ idx, int row, float* __restrict__ out,
                          int heads, int kv_heads, int t, float scale) {
  ggml_cuda_pdl_sync();
  extern __shared__ __align__(16) __half gathered[];
  __half* kbuf = gathered;
  __half* vbuf = gathered + (kGather * kAttnStride);
  auto* sbuf = reinterpret_cast<float*>(vbuf + (kGather * kAttnStride));
  constexpr int kPack = 4;
  constexpr int kIdxChunk = 64;
  __shared__ std::int32_t idx_cache[kPack][kIdxChunk];  // 1 KiB: coalesced SMEM staging
  __shared__ int m_base[kPack];
  __shared__ int m_pos[kPack];
  __shared__ int u_tok_s;
  __shared__ int u_pos_s;
  __shared__ std::int32_t u_cell[2][kGather];
  __shared__ std::uint8_t u_mask[2][kGather];
  __shared__ int u_count[2];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..3
  const int pair = warp >> 1;  // 0..1
  const int hw = warp & 1;     // 0: cols 0..127; 1: cols 128..255
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;
  const int r0 = static_cast<int>(blockIdx.x) * kPack;
  const int kh = static_cast<int>(blockIdx.y);
  const int group = heads / kv_heads;
  const int r_lo = r0 + (2 * pair);
  const int r_hi = r_lo + 1;

  // Verify whether all active lists are strictly ascending (1 warp per token).
  int local_sorted = 1;
  if (r0 + warp < t) {
    const std::int32_t* lp = idx + (static_cast<std::int64_t>(r0 + warp) * row);
    for (int i = lane; i < row - 1; i += 32) {
      const int a = __ldg(lp + i);
      const int b = __ldg(lp + i + 1);
      if (a < 0) {
        if (b >= 0) local_sorted = 0;
      } else if (b >= 0 && b <= a) {
        local_sorted = 0;
      }
    }
  }
  const bool all_sorted = __syncthreads_and(local_sorted) != 0;

  if (tid < kPack) {
    m_base[tid] = 0;
    m_pos[tid] = 0;
    if (tid == 0) {
      u_tok_s = 0;
      u_pos_s = 0;
    }
  }
  // Cooperative coalesced initial load of idx_cache[0..3][0..63] (1 warp per token).
  {
    const bool active_w = (r0 + warp) < t;
    const std::int32_t* lp =
        active_w ? (idx + (static_cast<std::int64_t>(r0 + warp) * row)) : nullptr;
    const int v0 = (active_w && lane < row) ? __ldg(lp + lane) : -1;
    const int v1 = (active_w && (lane + 32) < row) ? __ldg(lp + lane + 32) : -1;
    idx_cache[warp][lane] = (v0 >= 0 && v0 < cells) ? v0 : INT32_MAX;
    idx_cache[warp][lane + 32] = (v1 >= 0 && v1 < cells) ? v1 : INT32_MAX;
  }

  // Pack 2 tokens' query heads into rows 0..7 (r_lo) and 8..15 (r_hi).
  const int col_base = hw * (kHead / 2);
  const auto qpair = [&](int r_tok, int h, int col) -> std::uint32_t {
    if (r_tok >= t || h >= group) {
      return 0U;
    }
    const float* qrow =
        q +
        (((static_cast<std::int64_t>(r_tok) * heads) + (static_cast<std::int64_t>(kh) * group)) *
         kHead);
    const float2 x = __ldg(reinterpret_cast<const float2*>(qrow + (h * kHead) + col));
    return PackHalf2(x.x * scale, x.y * scale);
  };
  std::uint32_t qa[kHalfSteps][4];
#pragma unroll
  for (int kk = 0; kk < kHalfSteps; ++kk) {
    const int col = col_base + (kk * 16) + (2 * tig);
    qa[kk][0] = qpair(r_lo, g, col);
    qa[kk][1] = qpair(r_hi, g, col);
    qa[kk][2] = qpair(r_lo, g, col + 8);
    qa[kk][3] = qpair(r_hi, g, col + 8);
  }

  constexpr int kWarpOutTiles = (kHead / 2) / 8;  // 16
  float o[kWarpOutTiles][4];
#pragma unroll
  for (int nt = 0; nt < kWarpOutTiles; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      o[nt][e] = 0.0f;
    }
  }
  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float l0 = 0.0f;
  float l1 = 0.0f;

  constexpr bool kAsyncF16 = (kMode == QsaKvMode::kF16);
  const std::int64_t head_offset = static_cast<std::int64_t>(kh) * kHead;

  // Cooperatively refill idx_cache[warp] whenever m_pos[warp] >= kIdxChunk - kGather - 4 (44).
  const auto maybe_refill_idx = [&]() {
    if (!all_sorted) return;
    const int pos = m_pos[warp];
    if (pos >= kIdxChunk - kGather - 4) {
      const int new_base = m_base[warp] + pos;
      const bool active_w = (r0 + warp) < t;
      const std::int32_t* lp =
          active_w ? (idx + (static_cast<std::int64_t>(r0 + warp) * row)) : nullptr;
      const int v0 = (active_w && (new_base + lane) < row) ? __ldg(lp + new_base + lane) : -1;
      const int v1 =
          (active_w && (new_base + lane + 32) < row) ? __ldg(lp + new_base + lane + 32) : -1;
      idx_cache[warp][lane] = (v0 >= 0 && v0 < cells) ? v0 : INT32_MAX;
      idx_cache[warp][lane + 32] = (v1 >= 0 && v1 < cells) ? v1 : INT32_MAX;
      if (lane == 0) {
        m_base[warp] = new_base;
        m_pos[warp] = 0;
      }
    }
  };

  // Pure-SMEM block-accelerated 4-way sorted merge by tid == 0 (0 global loads!).
  const auto fill_union_tile = [&](int bidx) {
    if (tid != 0) return;
    int cnt = 0;
    if (all_sorted) {
      int p0 = m_pos[0], p1 = m_pos[1], p2 = m_pos[2], p3 = m_pos[3];
      int c0 = idx_cache[0][p0], c1 = idx_cache[1][p1], c2 = idx_cache[2][p2],
          c3 = idx_cache[3][p3];
      int i = 0;
      while (i < kGather) {
        const int mn = min(min(c0, c1), min(c2, c3));
        if (mn == INT32_MAX) {
          for (; i < kGather; ++i) {
            u_cell[bidx][i] = -1;
            u_mask[bidx][i] = 0U;
          }
          break;
        }
        std::uint8_t mask = 0U;
        bool block4_ok = ((mn & 3) == 0) && (i + 4 <= kGather);
        if (c0 == mn) {
          mask |= 1U;
          if (block4_ok && idx_cache[0][p0 + 3] != mn + 3) block4_ok = false;
        } else if (c0 < mn + 4) {
          block4_ok = false;
        }
        if (c1 == mn) {
          mask |= 2U;
          if (block4_ok && idx_cache[1][p1 + 3] != mn + 3) block4_ok = false;
        } else if (c1 < mn + 4) {
          block4_ok = false;
        }
        if (c2 == mn) {
          mask |= 4U;
          if (block4_ok && idx_cache[2][p2 + 3] != mn + 3) block4_ok = false;
        } else if (c2 < mn + 4) {
          block4_ok = false;
        }
        if (c3 == mn) {
          mask |= 8U;
          if (block4_ok && idx_cache[3][p3 + 3] != mn + 3) block4_ok = false;
        } else if (c3 < mn + 4) {
          block4_ok = false;
        }
        if (block4_ok) {
          if (mask & 1U) {
            p0 += 4;
            c0 = idx_cache[0][p0];
          }
          if (mask & 2U) {
            p1 += 4;
            c1 = idx_cache[1][p1];
          }
          if (mask & 4U) {
            p2 += 4;
            c2 = idx_cache[2][p2];
          }
          if (mask & 8U) {
            p3 += 4;
            c3 = idx_cache[3][p3];
          }
          u_cell[bidx][i + 0] = mn;
          u_cell[bidx][i + 1] = mn + 1;
          u_cell[bidx][i + 2] = mn + 2;
          u_cell[bidx][i + 3] = mn + 3;
          u_mask[bidx][i + 0] = mask;
          u_mask[bidx][i + 1] = mask;
          u_mask[bidx][i + 2] = mask;
          u_mask[bidx][i + 3] = mask;
          i += 4;
          cnt += 4;
        } else {
          if (mask & 1U) {
            ++p0;
            c0 = idx_cache[0][p0];
          }
          if (mask & 2U) {
            ++p1;
            c1 = idx_cache[1][p1];
          }
          if (mask & 4U) {
            ++p2;
            c2 = idx_cache[2][p2];
          }
          if (mask & 8U) {
            ++p3;
            c3 = idx_cache[3][p3];
          }
          u_cell[bidx][i] = mn;
          u_mask[bidx][i] = mask;
          ++i;
          ++cnt;
        }
      }
      m_pos[0] = p0;
      m_pos[1] = p1;
      m_pos[2] = p2;
      m_pos[3] = p3;
    } else {
      int u_tok = u_tok_s;
      int u_pos = u_pos_s;
      for (int i = 0; i < kGather; ++i) {
        int found = -1;
        std::uint8_t mask = 0U;
        while (u_tok < kPack) {
          if (r0 + u_tok >= t || u_pos >= row) {
            ++u_tok;
            u_pos = 0;
            continue;
          }
          const int cval = idx[(static_cast<std::int64_t>(r0 + u_tok) * row) + u_pos++];
          if (cval < 0) {
            ++u_tok;
            u_pos = 0;
            continue;
          }
          if (cval < cells) {
            found = cval;
            mask = static_cast<std::uint8_t>(1U << u_tok);
            break;
          }
        }
        u_cell[bidx][i] = found;
        u_mask[bidx][i] = mask;
        if (found >= 0) ++cnt;
      }
      u_tok_s = u_tok;
      u_pos_s = u_pos;
    }
    u_count[bidx] = cnt;
  };

  const auto gather_tile = [&](int bidx, __half* buf, const char* base) {
#pragma unroll
    for (int i = warp; i < kGather; i += kPrefillPackWarps) {
      const int cell = u_cell[bidx][i];
      const bool valid = cell >= 0 && cell < cells;
      if constexpr (kMode == QsaKvMode::kQ8_0) {
        uint4 packed{0, 0, 0, 0};
        if (valid) {
          const auto* b = reinterpret_cast<const block_q8_0*>(
                              base + (static_cast<std::int64_t>(cell) * kv_row_bytes)) +
                          (kh * (kHead / 32)) + (lane / 4);
          const float d = __half2float(b->d);
          const int8_t* qs = b->qs + ((lane % 4) * 8);
          packed.x = PackHalf2(static_cast<float>(qs[0]) * d, static_cast<float>(qs[1]) * d);
          packed.y = PackHalf2(static_cast<float>(qs[2]) * d, static_cast<float>(qs[3]) * d);
          packed.z = PackHalf2(static_cast<float>(qs[4]) * d, static_cast<float>(qs[5]) * d);
          packed.w = PackHalf2(static_cast<float>(qs[6]) * d, static_cast<float>(qs[7]) * d);
        }
        *reinterpret_cast<uint4*>(buf + (i * kAttnStride) + (SwizzleCol8(i, lane) * 8)) = packed;
      } else if constexpr (kMode == QsaKvMode::kFp8) {
        uint4 packed{0, 0, 0, 0};
        if (valid) {
          const uint2 raw = *reinterpret_cast<const uint2*>(
              base + (static_cast<std::int64_t>(cell) * kv_row_bytes) + head_offset + (lane * 8));
          packed.x = PackHalf2Raw(
              __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(raw.x), __NV_E4M3));
          packed.y = PackHalf2Raw(
              __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(raw.x >> 16), __NV_E4M3));
          packed.z = PackHalf2Raw(
              __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(raw.y), __NV_E4M3));
          packed.w = PackHalf2Raw(
              __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(raw.y >> 16), __NV_E4M3));
        }
        *reinterpret_cast<uint4*>(buf + (i * kAttnStride) + (SwizzleCol8(i, lane) * 8)) = packed;
      } else {
        const auto* base_f16 = reinterpret_cast<const __half*>(base);
        CopyAsync16(buf + (i * kAttnStride) + (SwizzleCol8(i, lane) * 8),
                    valid ? reinterpret_cast<const __half*>(
                                base + (static_cast<std::int64_t>(cell) * kv_row_bytes)) +
                                head_offset + (lane * 8)
                          : base_f16,
                    valid);
      }
    }
    if constexpr (kAsyncF16) {
      CopyCommit();
    }
  };

  int cur_buf = 0;
  __syncthreads();  // initial idx_cache + m_pos ready
  fill_union_tile(0);
  __syncthreads();
  if (u_count[0] > 0) {
    gather_tile(0, kbuf, k);
    gather_tile(0, vbuf, v);
  }

  const int lo_bit = 2 * pair;
  const int hi_bit = lo_bit + 1;

  while (u_count[cur_buf] > 0) {
    const int nxt_buf = cur_buf ^ 1;
    maybe_refill_idx();
    if constexpr (kAsyncF16) {
      CopyWait<1>();  // this tile's K (its V may still be in flight)
    }
    __syncthreads();
    fill_union_tile(nxt_buf);
    const int mine_mask = lane < kGather ? static_cast<int>(u_mask[cur_buf][lane]) : 0;

    float sc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        sc[nt][e] = 0.0f;
      }
    }
#pragma unroll
    for (int kk = 0; kk < kHalfSteps; ++kk) {
      std::uint32_t b[4];
      const int row_k = (lane % 8) + ((lane / 16) * 8);
      const int col8_k = (col_base / 8) + (kk * 2) + ((lane / 8) % 2);
      Ldmatrix4(b, kbuf + (row_k * kAttnStride) + (SwizzleCol8(row_k, col8_k) * 8));
      MmaF16(sc[0], qa[kk], b[0], b[1]);
      MmaF16(sc[1], qa[kk], b[2], b[3]);
    }
    float* p_sbuf = sbuf + (static_cast<std::size_t>(pair) * kAttnWarps * 32 * 8);
    float* my_sc = p_sbuf + (((hw * 32) + lane) * 8);
    my_sc[0] = sc[0][0];
    my_sc[1] = sc[0][1];
    my_sc[2] = sc[0][2];
    my_sc[3] = sc[0][3];
    my_sc[4] = sc[1][0];
    my_sc[5] = sc[1][1];
    my_sc[6] = sc[1][2];
    my_sc[7] = sc[1][3];
    __syncthreads();
    const bool more = u_count[nxt_buf] > 0;
    if (more) {
      gather_tile(nxt_buf, kbuf, k);
    }
    const float* sc0 = p_sbuf + (lane * 8);
    const float* sc1 = p_sbuf + ((32 + lane) * 8);
    sc[0][0] = sc0[0] + sc1[0];
    sc[0][1] = sc0[1] + sc1[1];
    sc[0][2] = sc0[2] + sc1[2];
    sc[0][3] = sc0[3] + sc1[3];
    sc[1][0] = sc0[4] + sc1[4];
    sc[1][1] = sc0[5] + sc1[5];
    sc[1][2] = sc0[6] + sc1[6];
    sc[1][3] = sc0[7] + sc1[7];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int um = __shfl_sync(kFull, mine_mask, (nt * 8) + (2 * tig) + j);
        if (((um >> lo_bit) & 1) == 0) {
          sc[nt][j] = -INFINITY;
        }
        if (((um >> hi_bit) & 1) == 0) {
          sc[nt][2 + j] = -INFINITY;
        }
      }
    }
    float x0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
    float x1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
    x0 = fmaxf(x0, __shfl_xor_sync(kFull, x0, 1));
    x0 = fmaxf(x0, __shfl_xor_sync(kFull, x0, 2));
    x1 = fmaxf(x1, __shfl_xor_sync(kFull, x1, 1));
    x1 = fmaxf(x1, __shfl_xor_sync(kFull, x1, 2));
    const float n0 = fmaxf(m0, x0);
    const float n1 = fmaxf(m1, x1);
    const float a0 = n0 == -INFINITY ? 1.0f : __expf(m0 - n0);
    const float a1 = n1 == -INFINITY ? 1.0f : __expf(m1 - n1);
    float p[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      p[nt][0] = n0 == -INFINITY ? 0.0f : __expf(sc[nt][0] - n0);
      p[nt][1] = n0 == -INFINITY ? 0.0f : __expf(sc[nt][1] - n0);
      p[nt][2] = n1 == -INFINITY ? 0.0f : __expf(sc[nt][2] - n1);
      p[nt][3] = n1 == -INFINITY ? 0.0f : __expf(sc[nt][3] - n1);
    }
    float s0 = (p[0][0] + p[0][1]) + (p[1][0] + p[1][1]);
    float s1 = (p[0][2] + p[0][3]) + (p[1][2] + p[1][3]);
    s0 += __shfl_xor_sync(kFull, s0, 1);
    s0 += __shfl_xor_sync(kFull, s0, 2);
    s1 += __shfl_xor_sync(kFull, s1, 1);
    s1 += __shfl_xor_sync(kFull, s1, 2);
    l0 = (l0 * a0) + s0;
    l1 = (l1 * a1) + s1;
    m0 = n0;
    m1 = n1;
#pragma unroll
    for (int nt = 0; nt < kWarpOutTiles; ++nt) {
      o[nt][0] *= a0;
      o[nt][1] *= a0;
      o[nt][2] *= a1;
      o[nt][3] *= a1;
    }
    const std::uint32_t pa[4] = {PackHalf2(p[0][0], p[0][1]), PackHalf2(p[0][2], p[0][3]),
                                 PackHalf2(p[1][0], p[1][1]), PackHalf2(p[1][2], p[1][3])};
    if constexpr (kAsyncF16) {
      if (more) {
        CopyWait<1>();
      } else {
        CopyWait<0>();
      }
    }
    __syncthreads();
#pragma unroll
    for (int np = 0; np < kHalfSteps; ++np) {
      std::uint32_t b[4];
      const int row_v = (lane % 8) + (((lane / 8) % 2) * 8);
      const int col8_v = (col_base / 8) + (np * 2) + (lane / 16);
      Ldmatrix4Trans(b, vbuf + (row_v * kAttnStride) + (SwizzleCol8(row_v, col8_v) * 8));
      MmaF16(o[2 * np], pa, b[0], b[1]);
      MmaF16(o[(2 * np) + 1], pa, b[2], b[3]);
    }
    __syncthreads();
    if (more) {
      gather_tile(nxt_buf, vbuf, v);
    }
    cur_buf = nxt_buf;
  }
  if constexpr (kAsyncF16) {
    CopyWait<0>();
  }
  ggml_cuda_pdl_lc();

  const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
  const float i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
  if (r_lo < t && g < group) {
    float* dst_lo =
        out +
        (((static_cast<std::int64_t>(r_lo) * heads) + (static_cast<std::int64_t>(kh) * group)) *
         kHead);
#pragma unroll
    for (int nt = 0; nt < kWarpOutTiles; ++nt) {
      const int col = col_base + (nt * 8) + (2 * tig);
      *reinterpret_cast<float2*>(dst_lo + (g * kHead) + col) =
          make_float2(o[nt][0] * i0, o[nt][1] * i0);
    }
  }
  if (r_hi < t && g < group) {
    float* dst_hi =
        out +
        (((static_cast<std::int64_t>(r_hi) * heads) + (static_cast<std::int64_t>(kh) * group)) *
         kHead);
#pragma unroll
    for (int nt = 0; nt < kWarpOutTiles; ++nt) {
      const int col = col_base + (nt * 8) + (2 * tig);
      *reinterpret_cast<float2*>(dst_hi + (g * kHead) + col) =
          make_float2(o[nt][2] * i1, o[nt][3] * i1);
    }
  }
}

// Multi-row verify KV reuse for F16 QSA attention (t = 2..4, cells <= 32768):
// builds the exact sorted union of the t tokens' selected cell lists with a
// per-cell t-bit visibility mask, then runs 2*t warps per CTA so all t tokens
// share a single cooperative cp.async gather of K and V into SMEM.
constexpr int kVerifyMaxCells = 32768;
constexpr int kVerifyMaxWords = kVerifyMaxCells / 32;  // 1024
constexpr int kUnionThreads = 256;
constexpr int kUnionWordsPerThread = kVerifyMaxWords / kUnionThreads;  // 4

template <int kT>
__global__ void __launch_bounds__(kUnionThreads)
    QsaUnionCellsKernel(const std::int32_t* __restrict__ idx, int row, int cells,
                        std::int32_t* __restrict__ union_cells,
                        std::uint8_t* __restrict__ union_mask,
                        std::int32_t* __restrict__ union_count) {
  ggml_cuda_pdl_sync();
  __shared__ std::uint32_t bits[kT][kVerifyMaxWords];
  __shared__ std::uint32_t warp_totals[kUnionThreads / 32];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int words = (cells + 31) >> 5;
  for (int w = tid; w < words; w += kUnionThreads) {
#pragma unroll
    for (int r = 0; r < kT; ++r) {
      bits[r][w] = 0U;
    }
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < kT; ++r) {
    const std::int32_t* list = idx + (static_cast<std::int64_t>(r) * row);
    for (int i = tid; i < row; i += kUnionThreads) {
      const int c = list[i];
      if (c >= 0 && c < cells) {
        atomicOr(&bits[r][c >> 5], 1U << (c & 31));
      }
    }
  }
  __syncthreads();
  const int w0 = tid * kUnionWordsPerThread;
  std::uint32_t u[kUnionWordsPerThread];
  std::uint32_t my_cnt = 0U;
#pragma unroll
  for (int j = 0; j < kUnionWordsPerThread; ++j) {
    const int w = w0 + j;
    std::uint32_t uw = 0U;
    if (w < words) {
#pragma unroll
      for (int r = 0; r < kT; ++r) {
        uw |= bits[r][w];
      }
    }
    u[j] = uw;
    my_cnt += static_cast<std::uint32_t>(__popc(uw));
  }
  std::uint32_t x = my_cnt;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const std::uint32_t y = __shfl_up_sync(kFull, x, offset);
    if (lane >= offset) {
      x += y;
    }
  }
  if (lane == 31) {
    warp_totals[warp] = x;
  }
  __syncthreads();
  std::uint32_t before = 0U;
  std::uint32_t total = 0U;
#pragma unroll
  for (int w = 0; w < kUnionThreads / 32; ++w) {
    before += w < warp ? warp_totals[w] : 0U;
    total += warp_totals[w];
  }
  std::uint32_t out_at = (x - my_cnt) + before;
#pragma unroll
  for (int j = 0; j < kUnionWordsPerThread; ++j) {
    std::uint32_t m = u[j];
    const int w = w0 + j;
    while (m != 0U) {
      const int bit = __ffs(static_cast<int>(m)) - 1;
      m &= m - 1U;
      std::uint8_t rmask = 0U;
#pragma unroll
      for (int r = 0; r < kT; ++r) {
        if ((bits[r][w] >> bit) & 1U) {
          rmask |= static_cast<std::uint8_t>(1U << r);
        }
      }
      union_cells[out_at] = (w << 5) + bit;
      union_mask[out_at] = rmask;
      ++out_at;
    }
  }
  const int padded =
      static_cast<int>((total + (kGather - 1U)) & ~static_cast<std::uint32_t>(kGather - 1));
  for (int i = static_cast<int>(total) + tid; i < padded; i += kUnionThreads) {
    union_cells[i] = -1;
    union_mask[i] = 0U;
  }
  if (tid == 0) {
    union_count[0] = static_cast<std::int32_t>(total);
  }
  __syncthreads();
  ggml_cuda_pdl_lc();
}

template <int kT>
__global__ void __launch_bounds__(kT * kAttnWarps * 32)
    QsaAttnVerifyKernel(const float* __restrict__ q, const char* __restrict__ k,
                        const char* __restrict__ v, std::int64_t kv_row_bytes, int cells,
                        const std::int32_t* __restrict__ union_cells,
                        const std::uint8_t* __restrict__ union_mask,
                        const std::int32_t* __restrict__ union_count, float* __restrict__ out,
                        float* __restrict__ partial, int heads, int kv_heads, int shares,
                        float scale) {
  ggml_cuda_pdl_sync();
  constexpr int kTotalWarps = kT * kAttnWarps;
  extern __shared__ __align__(16) __half gathered[];
  __half* kbuf = gathered;
  __half* vbuf = gathered + (kGather * kAttnStride);
  auto* sbuf = reinterpret_cast<float*>(vbuf + (kGather * kAttnStride));
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int r = warp >> 1;
  const int hw = warp & 1;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;
  const int item = static_cast<int>(blockIdx.x);
  const int share = item % shares;
  const int kh = item / shares;
  const int group = heads / kv_heads;
  const int total_union = union_count[0];
  const int gathers = (total_union + kGather - 1) / kGather;
  const int per = (gathers + shares - 1) / shares;
  const int c0 = share * per;
  const int c1 = min(gathers, c0 + per);

  const int col_base = hw * (kHead / 2);
  const float* qrow =
      q +
      (((static_cast<std::int64_t>(r) * heads) + (static_cast<std::int64_t>(kh) * group)) * kHead);
  const auto qpair = [&](int h, int col) -> std::uint32_t {
    if (h >= group) {
      return 0U;
    }
    const float2 x = *reinterpret_cast<const float2*>(qrow + (h * kHead) + col);
    return PackHalf2(x.x * scale, x.y * scale);
  };
  std::uint32_t qa[kHalfSteps][4];
#pragma unroll
  for (int kk = 0; kk < kHalfSteps; ++kk) {
    const int col = col_base + (kk * 16) + (2 * tig);
    qa[kk][0] = qpair(g, col);
    qa[kk][1] = qpair(g + 8, col);
    qa[kk][2] = qpair(g, col + 8);
    qa[kk][3] = qpair(g + 8, col + 8);
  }
  constexpr int kWarpOutTiles = (kHead / 2) / 8;  // 16
  float o[kWarpOutTiles][4];
#pragma unroll
  for (int nt = 0; nt < kWarpOutTiles; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      o[nt][e] = 0.0f;
    }
  }
  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float l0 = 0.0f;
  float l1 = 0.0f;
  const std::int64_t head_offset = static_cast<std::int64_t>(kh) * kHead;
  const auto gather = [&](int c, __half* buf, const char* base) {
    const int mine = lane < kGather ? union_cells[(c * kGather) + lane] : -1;
    const auto* base_f16 = reinterpret_cast<const __half*>(base);
#pragma unroll
    for (int i = warp; i < kGather; i += kTotalWarps) {
      const int cell = __shfl_sync(kFull, mine, i);
      const bool valid = cell >= 0 && cell < cells;
      CopyAsync16(buf + (i * kAttnStride) + (SwizzleCol8(i, lane) * 8),
                  valid ? reinterpret_cast<const __half*>(
                              base + (static_cast<std::int64_t>(cell) * kv_row_bytes)) +
                              head_offset + (lane * 8)
                        : base_f16,
                  valid);
    }
    CopyCommit();
  };
  if (c0 < c1) {
    gather(c0, kbuf, k);
    gather(c0, vbuf, v);
  }
  for (int c = c0; c < c1; ++c) {
    const int mine_mask = lane < kGather ? static_cast<int>(union_mask[(c * kGather) + lane]) : 0;
    const bool more = c + 1 < c1;
    CopyWait<1>();  // this gather's K (its V may still be in flight)
    __syncthreads();
    float sc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        sc[nt][e] = 0.0f;
      }
    }
#pragma unroll
    for (int kk = 0; kk < kHalfSteps; ++kk) {
      std::uint32_t b[4];
      const int row_k = (lane % 8) + ((lane / 16) * 8);
      const int col8_k = (col_base / 8) + (kk * 2) + ((lane / 8) % 2);
      Ldmatrix4(b, kbuf + (row_k * kAttnStride) + (SwizzleCol8(row_k, col8_k) * 8));
      MmaF16(sc[0], qa[kk], b[0], b[1]);
      MmaF16(sc[1], qa[kk], b[2], b[3]);
    }
    float* r_sbuf = sbuf + (static_cast<std::size_t>(r) * kAttnWarps * 32 * 8);
    float* my_sc = r_sbuf + (((hw * 32) + lane) * 8);
    my_sc[0] = sc[0][0];
    my_sc[1] = sc[0][1];
    my_sc[2] = sc[0][2];
    my_sc[3] = sc[0][3];
    my_sc[4] = sc[1][0];
    my_sc[5] = sc[1][1];
    my_sc[6] = sc[1][2];
    my_sc[7] = sc[1][3];
    __syncthreads();
    if (more) {
      gather(c + 1, kbuf, k);
    }
    const float* sc0 = r_sbuf + (lane * 8);
    const float* sc1 = r_sbuf + ((32 + lane) * 8);
    sc[0][0] = sc0[0] + sc1[0];
    sc[0][1] = sc0[1] + sc1[1];
    sc[0][2] = sc0[2] + sc1[2];
    sc[0][3] = sc0[3] + sc1[3];
    sc[1][0] = sc0[4] + sc1[4];
    sc[1][1] = sc0[5] + sc1[5];
    sc[1][2] = sc0[6] + sc1[6];
    sc[1][3] = sc0[7] + sc1[7];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int um = __shfl_sync(kFull, mine_mask, (nt * 8) + (2 * tig) + j);
        if (((um >> r) & 1) == 0) {
          sc[nt][j] = -INFINITY;
          sc[nt][2 + j] = -INFINITY;
        }
      }
    }
    float x0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
    float x1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
    x0 = fmaxf(x0, __shfl_xor_sync(kFull, x0, 1));
    x0 = fmaxf(x0, __shfl_xor_sync(kFull, x0, 2));
    x1 = fmaxf(x1, __shfl_xor_sync(kFull, x1, 1));
    x1 = fmaxf(x1, __shfl_xor_sync(kFull, x1, 2));
    const float n0 = fmaxf(m0, x0);
    const float n1 = fmaxf(m1, x1);
    const float a0 = n0 == -INFINITY ? 1.0f : __expf(m0 - n0);
    const float a1 = n1 == -INFINITY ? 1.0f : __expf(m1 - n1);
    float p[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      p[nt][0] = n0 == -INFINITY ? 0.0f : __expf(sc[nt][0] - n0);
      p[nt][1] = n0 == -INFINITY ? 0.0f : __expf(sc[nt][1] - n0);
      p[nt][2] = n1 == -INFINITY ? 0.0f : __expf(sc[nt][2] - n1);
      p[nt][3] = n1 == -INFINITY ? 0.0f : __expf(sc[nt][3] - n1);
    }
    float s0 = (p[0][0] + p[0][1]) + (p[1][0] + p[1][1]);
    float s1 = (p[0][2] + p[0][3]) + (p[1][2] + p[1][3]);
    s0 += __shfl_xor_sync(kFull, s0, 1);
    s0 += __shfl_xor_sync(kFull, s0, 2);
    s1 += __shfl_xor_sync(kFull, s1, 1);
    s1 += __shfl_xor_sync(kFull, s1, 2);
    l0 = (l0 * a0) + s0;
    l1 = (l1 * a1) + s1;
    m0 = n0;
    m1 = n1;
#pragma unroll
    for (int nt = 0; nt < kWarpOutTiles; ++nt) {
      o[nt][0] *= a0;
      o[nt][1] *= a0;
      o[nt][2] *= a1;
      o[nt][3] *= a1;
    }
    const std::uint32_t pa[4] = {PackHalf2(p[0][0], p[0][1]), PackHalf2(p[0][2], p[0][3]),
                                 PackHalf2(p[1][0], p[1][1]), PackHalf2(p[1][2], p[1][3])};
    if (more) {
      CopyWait<1>();  // this gather's V (the next K may still be in flight)
    } else {
      CopyWait<0>();
    }
    __syncthreads();
#pragma unroll
    for (int np = 0; np < kHalfSteps; ++np) {
      std::uint32_t b[4];
      const int row_v = (lane % 8) + (((lane / 8) % 2) * 8);
      const int col8_v = (col_base / 8) + (np * 2) + (lane / 16);
      Ldmatrix4Trans(b, vbuf + (row_v * kAttnStride) + (SwizzleCol8(row_v, col8_v) * 8));
      MmaF16(o[2 * np], pa, b[0], b[1]);
      MmaF16(o[(2 * np) + 1], pa, b[2], b[3]);
    }
    __syncthreads();
    if (more) {
      gather(c + 1, vbuf, v);
    }
  }
  CopyWait<0>();
  ggml_cuda_pdl_lc();
  if (shares == 1) {
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    const float i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    float* dst =
        out + (((static_cast<std::int64_t>(r) * heads) + (static_cast<std::int64_t>(kh) * group)) *
               kHead);
#pragma unroll
    for (int nt = 0; nt < kWarpOutTiles; ++nt) {
      const int col = col_base + (nt * 8) + (2 * tig);
      if (g < group) {
        *reinterpret_cast<float2*>(dst + (g * kHead) + col) =
            make_float2(o[nt][0] * i0, o[nt][1] * i0);
      }
      if (g + 8 < group) {
        *reinterpret_cast<float2*>(dst + ((g + 8) * kHead) + col) =
            make_float2(o[nt][2] * i1, o[nt][3] * i1);
      }
    }
    return;
  }
  const std::int64_t part_item = ((static_cast<std::int64_t>(r) * kv_heads) + kh) * shares + share;
  float* part = partial + (part_item * group * (2 + kHead));
  if (hw == 0 && tig == 0) {
    if (g < group) {
      part[g] = m0;
      part[group + g] = l0;
    }
    if (g + 8 < group) {
      part[g + 8] = m1;
      part[group + g + 8] = l1;
    }
  }
  float* rows = part + (2 * group);
#pragma unroll
  for (int nt = 0; nt < kWarpOutTiles; ++nt) {
    const int col = col_base + (nt * 8) + (2 * tig);
    if (g < group) {
      *reinterpret_cast<float2*>(rows + (g * kHead) + col) = make_float2(o[nt][0], o[nt][1]);
    }
    if (g + 8 < group) {
      *reinterpret_cast<float2*>(rows + ((g + 8) * kHead) + col) = make_float2(o[nt][2], o[nt][3]);
    }
  }
}

// A token's query head a block, a thread a value column: its shares'
// outputs rescaled to their common max and summed in share order.
__global__ void __launch_bounds__(kHead)
    QsaAttnCombineKernel(const float* __restrict__ partial, float* __restrict__ out, int heads,
                         int kv_heads, int shares) {
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  const int col = static_cast<int>(threadIdx.x);
  const int q = static_cast<int>(blockIdx.x) % heads;  // the query head
  const int r = static_cast<int>(blockIdx.x) / heads;
  const int group = heads / kv_heads;
  const int kh = q / group;
  const int h = q % group;
  const std::int64_t stride = static_cast<std::int64_t>(group) * (2 + kHead);
  const float* first =
      partial + ((((static_cast<std::int64_t>(r) * kv_heads) + kh) * shares) * stride);
  float m = -INFINITY;
  for (int s = 0; s < shares; ++s) {
    m = fmaxf(m, first[(s * stride) + h]);
  }
  float l = 0.0f;
  float acc = 0.0f;
  if (m != -INFINITY) {
    for (int s = 0; s < shares; ++s) {
      const float* part = first + (s * stride);
      const float ms = part[h];
      if (ms == -INFINITY) {
        continue;
      }
      const float w = __expf(ms - m);
      l += part[group + h] * w;
      acc += part[(2 * group) + (h * kHead) + col] * w;
    }
  }
  out[(((static_cast<std::int64_t>(r) * heads) + q) * kHead) + col] = l > 0.0f ? acc / l : 0.0f;
}

template <QsaKvMode kMode>
__global__ void __launch_bounds__(32)
    QsaAttnGenericKernel(const float* __restrict__ q, const char* __restrict__ k,
                         const char* __restrict__ v, std::int64_t kv_row_bytes, int cells,
                         const std::int32_t* __restrict__ idx, int row, float* __restrict__ out,
                         float* __restrict__ partial, int heads, int kv_heads, int shares, int d,
                         float scale) {
  const int lane = static_cast<int>(threadIdx.x);
  const int work = static_cast<int>(blockIdx.x);
  const int share = work % shares;
  const int qh = (work / shares) % heads;
  const int r = work / (shares * heads);
  const int group = heads / kv_heads;
  const int kh = qh / group;
  const int h = qh % group;
  const int item = ((r * kv_heads) + kh) * shares + share;
  const int gathers = row / kGather;
  const int per = (gathers + shares - 1) / shares;
  const int c0 = share * per;
  const int c1 = min(gathers, c0 + per);
  const std::int32_t* list = idx + (static_cast<std::int64_t>(r) * row);
  const float* qrow = q + (((static_cast<std::int64_t>(r) * heads) + qh) * d);

  float* part = nullptr;
  float* dst_row = nullptr;
  if (shares == 1) {
    dst_row = out + (((static_cast<std::int64_t>(r) * heads) + qh) * d);
  } else {
    const std::int64_t stride = static_cast<std::int64_t>(group) * (2 + d);
    part = partial + (static_cast<std::int64_t>(item) * stride);
    dst_row = part + (2 * group) + (static_cast<std::int64_t>(h) * d);
  }

  for (int col = lane; col < d; col += 32) {
    dst_row[col] = 0.0f;
  }

  float m = -INFINITY;
  float l = 0.0f;

  for (int c = c0; c < c1; ++c) {
    const int mine = lane < kGather ? list[(c * kGather) + lane] : -1;
    if (__shfl_sync(kFull, mine, 0) < 0) {
      break;
    }
    for (int i = 0; i < kGather; ++i) {
      const int cell = __shfl_sync(kFull, mine, i);
      if (cell < 0 || cell >= cells) {
        continue;
      }
      float score_lane = 0.0f;
      for (int col = lane; col < d; col += 32) {
        const float qv = __half2float(__float2half(qrow[col] * scale));
        float k_val = 0.0f;
        if constexpr (kMode == QsaKvMode::kQ8_0) {
          const auto* b = reinterpret_cast<const block_q8_0*>(
                              k + (static_cast<std::int64_t>(cell) * kv_row_bytes)) +
                          (static_cast<std::int64_t>(kh) * (d / 32)) + (col / 32);
          k_val = static_cast<float>(b->qs[col % 32]) * __half2float(b->d);
        } else if constexpr (kMode == QsaKvMode::kFp8) {
          const auto raw =
              static_cast<std::uint8_t>(k[(static_cast<std::int64_t>(cell) * kv_row_bytes) +
                                          (static_cast<std::int64_t>(kh) * d) + col]);
          const __half_raw hr = __nv_cvt_fp8_to_halfraw(raw, __NV_E4M3);
          k_val = __half2float(*reinterpret_cast<const __half*>(&hr));
        } else {
          const auto* k_row =
              reinterpret_cast<const __half*>(k + (static_cast<std::int64_t>(cell) * kv_row_bytes));
          k_val = __half2float(k_row[(static_cast<std::int64_t>(kh) * d) + col]);
        }
        score_lane += qv * k_val;
      }
      float score = score_lane;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        score += __shfl_xor_sync(kFull, score, mask, 32);
      }
      const float n_m = fmaxf(m, score);
      const float alpha = (n_m == -INFINITY) ? 1.0f : __expf(m - n_m);
      const float p = (n_m == -INFINITY) ? 0.0f : __expf(score - n_m);
      l = (l * alpha) + p;
      m = n_m;
      for (int col = lane; col < d; col += 32) {
        float v_val = 0.0f;
        if constexpr (kMode == QsaKvMode::kQ8_0) {
          const auto* b = reinterpret_cast<const block_q8_0*>(
                              v + (static_cast<std::int64_t>(cell) * kv_row_bytes)) +
                          (static_cast<std::int64_t>(kh) * (d / 32)) + (col / 32);
          v_val = static_cast<float>(b->qs[col % 32]) * __half2float(b->d);
        } else if constexpr (kMode == QsaKvMode::kFp8) {
          const auto raw =
              static_cast<std::uint8_t>(v[(static_cast<std::int64_t>(cell) * kv_row_bytes) +
                                          (static_cast<std::int64_t>(kh) * d) + col]);
          const __half_raw hr = __nv_cvt_fp8_to_halfraw(raw, __NV_E4M3);
          v_val = __half2float(*reinterpret_cast<const __half*>(&hr));
        } else {
          const auto* v_row =
              reinterpret_cast<const __half*>(v + (static_cast<std::int64_t>(cell) * kv_row_bytes));
          v_val = __half2float(v_row[(static_cast<std::int64_t>(kh) * d) + col]);
        }
        dst_row[col] = (dst_row[col] * alpha) + (p * v_val);
      }
    }
  }

  if (shares == 1) {
    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    for (int col = lane; col < d; col += 32) {
      dst_row[col] = l > 0.0f ? (dst_row[col] * inv_l) : 0.0f;
    }
  } else {
    if (lane == 0) {
      part[h] = m;
      part[group + h] = l;
    }
  }
}

__global__ void __launch_bounds__(256)
    QsaAttnCombineGenericKernel(const float* __restrict__ partial, float* __restrict__ out,
                                int heads, int kv_heads, int shares, int d) {
  const int q = static_cast<int>(blockIdx.x) % heads;  // the query head
  const int r = static_cast<int>(blockIdx.x) / heads;
  const int group = heads / kv_heads;
  const int kh = q / group;
  const int h = q % group;
  const std::int64_t stride = static_cast<std::int64_t>(group) * (2 + d);
  const float* first =
      partial + ((((static_cast<std::int64_t>(r) * kv_heads) + kh) * shares) * stride);
  float m = -INFINITY;
  for (int s = 0; s < shares; ++s) {
    m = fmaxf(m, first[(s * stride) + h]);
  }
  float l = 0.0f;
  if (m != -INFINITY) {
    for (int s = 0; s < shares; ++s) {
      const float* part = first + (s * stride);
      const float ms = part[h];
      if (ms == -INFINITY) {
        continue;
      }
      l += part[group + h] * __expf(ms - m);
    }
  }
  const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
  float* out_row = out + (((static_cast<std::int64_t>(r) * heads) + q) * d);
  for (int col = static_cast<int>(threadIdx.x); col < d; col += 256) {
    float acc = 0.0f;
    if (m != -INFINITY) {
      for (int s = 0; s < shares; ++s) {
        const float* part = first + (s * stride);
        const float ms = part[h];
        if (ms == -INFINITY) {
          continue;
        }
        acc += part[(2 * group) + (static_cast<std::int64_t>(h) * d) + col] * __expf(ms - m);
      }
    }
    out_row[col] = l > 0.0f ? (acc * inv_l) : 0.0f;
  }
}

unsigned Blocks(std::int64_t items, int threads) {
  return static_cast<unsigned>((items + threads - 1) / threads);
}

}  // namespace

std::expected<void, KernelFailure> RunQsaPrepStreaming(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckQsaPrepSchedule(node, true); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const auto* x = node->src[0];
    QsaPrepStreamingKernel<<<static_cast<unsigned>(node->ne[1] * node->ne[2]), 32, 0,
                             context.stream()>>>(
        static_cast<const float*>(x->data), static_cast<const float*>(node->src[1]->data),
        static_cast<const std::int32_t*>(node->src[2]->data), static_cast<float*>(node->data),
        static_cast<int>(node->ne[0]), static_cast<int>(node->ne[1]),
        static_cast<std::int64_t>(x->nb[1] / sizeof(float)), static_cast<std::int64_t>(node->ne[2]),
        QsaStreamingParamsOf(node));
  });
}

std::expected<void, KernelFailure> RunQsaPoolStreaming(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckQsaPoolSchedule(node, true); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const auto p = QsaStreamingParamsOf(node);
    const auto* raw = node->src[0];
    const auto* blocks = node->src[1];
    const auto t = node->src[3]->ne[0];
    const auto block_pos_stride = static_cast<int>(node->src[4]->ne[0] / 4);
    const bool block_pos_windowed = QsaPoolBlockPositionsWindowed(node);
    QsaPoolStreamingKernel<<<static_cast<unsigned>((t + p.step - 1) / p.step), 32, 0,
                             context.stream()>>>(
        static_cast<const float*>(raw->data), static_cast<std::int64_t>(raw->nb[1] / sizeof(float)),
        static_cast<int>(raw->ne[1]), static_cast<__nv_bfloat16*>(blocks->data),
        static_cast<int>(blocks->ne[1]), static_cast<const float*>(node->src[2]->data),
        static_cast<const std::int32_t*>(node->src[3]->data),
        static_cast<const std::int32_t*>(node->src[4]->data), block_pos_stride, block_pos_windowed,
        static_cast<int>(t), static_cast<int>(raw->ne[0]), p);
  });
}

std::expected<void, KernelFailure> RunQsaPool(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckQsaPoolSchedule(node, false); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* raw = node->src[0];
    const ggml_tensor* blocks = node->src[1];
    const int d = LlmpOpInt(node, 0);
    const int ratio = LlmpOpInt(node, 1);
    const int t = LlmpOpInt(node, 2);
    const int block_pos_stride = static_cast<int>(node->src[4]->ne[0] / 4);
    const bool block_pos_windowed = QsaPoolBlockPositionsWindowed(node);
    const auto sections = static_cast<std::uint32_t>(LlmpOpInt(node, 5));
    const ggml_cuda_kernel_launch_params params(
        dim3(static_cast<unsigned>((t + ratio - 1) / ratio)), dim3(32), 0, context.stream());
    ggml_cuda_kernel_launch(
        QsaPoolKernel, params, static_cast<const float*>(raw->data),
        static_cast<std::int64_t>(raw->nb[1] / sizeof(float)), static_cast<int>(raw->ne[1]),
        static_cast<__nv_bfloat16*>(blocks->data), static_cast<int>(blocks->ne[1]),
        static_cast<const float*>(node->src[2]->data),
        static_cast<const std::int32_t*>(node->src[3]->data),
        static_cast<const std::int32_t*>(node->src[4]->data), block_pos_stride, block_pos_windowed,
        t, d, ratio, LlmpOpFloat(node, 3), LlmpOpFloat(node, 4), sections);
  });
}

std::expected<void, KernelFailure> RunQsaOwnersPoolStore(LaunchContext& launch,
                                                         std::span<ggml_tensor* const> nodes) {
  std::array<const ggml_tensor*, 2 * kQsaOwnersPoolStoreMax> checked{};
  if (nodes.size() > checked.size()) return CheckQsaOwnersPoolStore({});
  std::copy(nodes.begin(), nodes.end(), checked.begin());
  if (auto r = CheckQsaOwnersPoolStore({checked.data(), nodes.size()}); !r) return r;
  const std::size_t n = nodes.size() / 2;
  const ggml_tensor* pool0 = nodes[n];
  QsaOwnersPoolStoreArgs args{};
  args.weight = static_cast<const float*>(pool0->src[2]->data);
  args.d = LlmpOpInt(pool0, 0);
  args.ratio = LlmpOpInt(pool0, 1);
  args.eps = LlmpOpFloat(pool0, 3);
  args.theta_scale = LlmpOpFloat(pool0, 4);
  args.sections = static_cast<std::uint32_t>(LlmpOpInt(pool0, 5));
  for (std::size_t i = 0; i < n; ++i) {
    const ggml_tensor* st = nodes[i];
    const ggml_tensor* pl = nodes[n + i];
    const ggml_tensor* raw = pl->src[0];
    const ggml_tensor* blocks = pl->src[1];
    QsaOwnerPoolStoreEntry& e = args.entries[i];
    e.values = static_cast<const float*>(st->src[0]->data);
    e.ids = st->src[1]->data;
    e.raw_cache = static_cast<float*>(st->data);
    e.blocks_cache = static_cast<__nv_bfloat16*>(blocks->data);
    e.positions = static_cast<const std::int32_t*>(pl->src[3]->data);
    e.block_positions = static_cast<const std::int32_t*>(pl->src[4]->data);
    e.values_row = static_cast<std::int64_t>(st->src[0]->nb[1] / sizeof(float));
    e.raw_row = static_cast<std::int64_t>(raw->nb[1] / sizeof(float));
    e.t = LlmpOpInt(pl, 2);
    e.cells = static_cast<int>(raw->ne[1]);
    e.cache_rows = static_cast<int>(st->ne[1]);
    e.n_blocks = static_cast<int>(blocks->ne[1]);
    e.block_pos_stride = static_cast<int>(pl->src[4]->ne[0] / 4);
    e.ids_i32 = st->src[1]->type == GGML_TYPE_I32;
    e.block_pos_windowed = QsaPoolBlockPositionsWindowed(pl);
  }
  const unsigned owners = static_cast<unsigned>(n);
  return launch.Run(base::Bytes(0), [args, owners](ggml_backend_cuda_context& context) {
    const ggml_cuda_kernel_launch_params params(dim3(owners), dim3(32), 0, context.stream());
    ggml_cuda_kernel_launch(QsaOwnersPoolStoreKernel, params, args);
  });
}

std::expected<void, KernelFailure> RunQsaTopK(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckQsaTopK(node); !checked) {
    return checked;
  }
  const std::uint64_t scratch = PlanQsaTopK(node);
  return launch.Run(base::Bytes(scratch), [node, scratch](ggml_backend_cuda_context& context) {
    const int n_blocks = LlmpOpInt(node, 0);
    const int width = LlmpOpInt(node, 1);
    const int ratio = LlmpOpInt(node, 2);
    const int t = LlmpOpInt(node, 3);
    const QsaTopKLayout layout{.t = t,
                               .n_blocks = n_blocks,
                               .width = width,
                               .ratio = ratio,
                               .d = node->src[0]->ne[0],
                               .heads = node->src[0]->ne[1]};
    const auto row = static_cast<int>(QsaTopKRow(width));
    const auto tiles = static_cast<int>(layout.tiles());
    const auto candidates = static_cast<int>(layout.candidates());
    ggml_cuda_pool_alloc<std::uint8_t> pool(context.pool(), scratch);
    std::uint8_t* base = pool.get();
    auto* keys = reinterpret_cast<std::uint32_t*>(base + QsaTopKLayout::keys());
    auto* query = reinterpret_cast<__nv_bfloat16*>(base + layout.query());
    auto* pairs = reinterpret_cast<uint2*>(base + layout.pairs());
    auto* counts = reinterpret_cast<std::uint32_t*>(base + layout.counts());
    const auto* q_f32 = static_cast<const float*>(node->src[0]->data);
    const auto* positions = static_cast<const std::int32_t*>(node->src[2]->data);
    const auto* blocks = static_cast<const __nv_bfloat16*>(node->src[1]->data);
    auto* out = static_cast<std::int32_t*>(node->data);
    const cudaStream_t stream = context.stream();
    const std::int64_t values = static_cast<std::int64_t>(t) * layout.d * layout.heads;
    if (layout.legacy_scores() && t <= kQsaTopKVecRows) {
      const bool small_blocks = n_blocks <= 4096;
      const int vthreads = small_blocks ? kVecThreadsSmall : kVecThreads;
      const ggml_cuda_kernel_launch_params score_params(
          dim3(Blocks(n_blocks, vthreads)), dim3(static_cast<unsigned>(vthreads)),
          static_cast<std::size_t>(values) * sizeof(float), stream);
      const auto launch_score = [&]<int kFixed>() {
        if (small_blocks) {
          ggml_cuda_kernel_launch(QsaScoreVecKernel<kFixed, kVecThreadsSmall>, score_params, q_f32,
                                  blocks, positions, keys, n_blocks, t, ratio);
        } else {
          ggml_cuda_kernel_launch(QsaScoreVecKernel<kFixed, kVecThreads>, score_params, q_f32,
                                  blocks, positions, keys, n_blocks, t, ratio);
        }
      };
      if (t == 1) {
        launch_score.template operator()<1>();
      } else if (t == 2) {
        launch_score.template operator()<2>();
      } else if (t == 3) {
        launch_score.template operator()<3>();
      } else if (t == 4) {
        launch_score.template operator()<4>();
      } else {
        launch_score.template operator()<0>();
      }
    } else {
      QsaQueryBf16Kernel<<<Blocks(values, 256), 256, 0, stream>>>(q_f32, query, values);
      if (!layout.legacy_scores()) {
        QsaScoreGenericKernel<<<dim3(Blocks(n_blocks, 128), static_cast<unsigned>(t)), 128, 0,
                                stream>>>(query, blocks, positions, keys, n_blocks,
                                          static_cast<int>(layout.d),
                                          static_cast<int>(layout.heads), ratio);
      } else {
        const unsigned columns = Blocks(n_blocks, kScoreBlocks);
        const unsigned groups =
            std::max(1U, std::min(Blocks(t, kScoreTokens), Blocks(192, static_cast<int>(columns))));
        const int per =
            static_cast<int>(Blocks(Blocks(t, static_cast<int>(groups)), kScoreTokens)) *
            kScoreTokens;
        const ggml_cuda_kernel_launch_params mma_params(dim3(columns, Blocks(t, per)), dim3(128),
                                                        kScoreShared, stream);
        ggml_cuda_kernel_launch(QsaScoreMmaKernel, mma_params, query, blocks, positions, keys,
                                n_blocks, t, ratio, per);
      }
    }
    if (tiles == 1) {
      const ggml_cuda_kernel_launch_params sel_params(dim3(1, static_cast<unsigned>(t)),
                                                      dim3(kSelectThreads), 0, stream);
      if (n_blocks <= kSmallSelectMaxBlocks) {
        ggml_cuda_kernel_launch(QsaSelectSmallKernel, sel_params, keys, positions, out, n_blocks,
                                width, ratio, row);
      } else {
        ggml_cuda_kernel_launch(QsaSelectTileKernel<true>, sel_params, keys, positions, out, pairs,
                                counts, n_blocks, width, ratio, row, candidates);
      }
      return;
    }
    // Multi-tile / long-context (64K-1M+): single-CTA streaming SMEM radix select.
    const ggml_cuda_kernel_launch_params stream_params(dim3(static_cast<unsigned>(t)),
                                                       dim3(kSelectThreads), 0, stream);
    ggml_cuda_kernel_launch(QsaSelectStreamKernel, stream_params, keys, positions, out, n_blocks,
                            width, ratio, row);
  });
}

std::expected<void, KernelFailure> RunQsaAttn(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckQsaAttn(node); !checked) {
    return checked;
  }
  const std::uint64_t scratch = PlanQsaAttn(node);
  return launch.Run(base::Bytes(scratch), [node, scratch](ggml_backend_cuda_context& context) {
    const ggml_tensor* k = node->src[1];
    const int heads = LlmpOpInt(node, 0);
    const int kv_heads = LlmpOpInt(node, 1);
    const int t = LlmpOpInt(node, 2);
    const int row = LlmpOpInt(node, 3);
    const int d = static_cast<int>(node->src[0]->ne[0]);
    const auto shares = static_cast<int>(QsaAttnShares(t, kv_heads, row));
    const bool legacy_mma = d == kHead && (heads / kv_heads) <= 16;
    ggml_cuda_pool_alloc<float> pool;
    float* partial = nullptr;
    if (scratch > 0) {
      pool.alloc(context.pool(), scratch / sizeof(float));
      partial = pool.get();
    }
    auto* out = static_cast<float*>(node->data);
    if (legacy_mma) {
      const int max_union =
          static_cast<int>(std::min<std::int64_t>(k->ne[1], static_cast<std::int64_t>(t) * row));
      const std::uint64_t union_cells_bytes = QsaTopKLayout::Align(
          static_cast<std::uint64_t>(max_union + kGather) * sizeof(std::int32_t));
      const std::uint64_t union_mask_bytes = QsaTopKLayout::Align(
          static_cast<std::uint64_t>(max_union + kGather) * sizeof(std::uint8_t));
      const std::uint64_t union_count_bytes = 256U;
      const std::uint64_t union_bytes = union_cells_bytes + union_mask_bytes + union_count_bytes;
      const std::uint64_t per_share_bytes = static_cast<std::uint64_t>(t) *
                                            static_cast<std::uint64_t>(kv_heads) *
                                            QsaAttnPartial(heads / kv_heads, d);
      const int max_vshares = (scratch > union_bytes && per_share_bytes > 0)
                                  ? static_cast<int>((scratch - union_bytes) / per_share_bytes)
                                  : 0;
      const int verify_shares = std::min(std::min(shares, 24), max_vshares);
      const bool use_verify =
          k->type == GGML_TYPE_F16 && t >= 2 && t <= 4 && k->ne[1] <= kVerifyMaxCells &&
          verify_shares >= 1 &&
          (verify_shares == 1
               ? union_bytes <= scratch
               : (union_bytes + (static_cast<std::uint64_t>(verify_shares) * per_share_bytes)) <=
                     scratch);
      if (use_verify) {
        auto* scratch_bytes = reinterpret_cast<std::uint8_t*>(partial);
        auto* union_cells = reinterpret_cast<std::int32_t*>(scratch_bytes);
        auto* union_mask = scratch_bytes + union_cells_bytes;
        auto* union_count =
            reinterpret_cast<std::int32_t*>(scratch_bytes + union_cells_bytes + union_mask_bytes);
        auto* verify_partial = reinterpret_cast<float*>(scratch_bytes + union_bytes);
        const ggml_cuda_kernel_launch_params union_params(dim3(1), dim3(kUnionThreads), 0,
                                                          context.stream());
        const auto launch_verify = [&]<int kT>() {
          ggml_cuda_kernel_launch(QsaUnionCellsKernel<kT>, union_params,
                                  static_cast<const std::int32_t*>(node->src[3]->data), row,
                                  static_cast<int>(k->ne[1]), union_cells, union_mask, union_count);
          const std::size_t smem =
              (static_cast<std::size_t>(2) * kGather * kAttnStride * sizeof(__half)) +
              (static_cast<std::size_t>(kT) * kAttnScoreBytes);
          const ggml_cuda_kernel_launch_params vparams(
              dim3(static_cast<unsigned>(kv_heads * verify_shares)),
              dim3(static_cast<unsigned>(kT * kAttnWarps * 32)), smem, context.stream());
          ggml_cuda_kernel_launch(
              QsaAttnVerifyKernel<kT>, vparams, static_cast<const float*>(node->src[0]->data),
              static_cast<const char*>(k->data), static_cast<const char*>(node->src[2]->data),
              static_cast<std::int64_t>(k->nb[1]), static_cast<int>(k->ne[1]), union_cells,
              union_mask, union_count, out, verify_partial, heads, kv_heads, verify_shares,
              LlmpOpFloat(node, 4));
        };
        if (t == 2) {
          launch_verify.template operator()<2>();
        } else if (t == 3) {
          launch_verify.template operator()<3>();
        } else {
          launch_verify.template operator()<4>();
        }
        if (verify_shares > 1) {
          const ggml_cuda_kernel_launch_params comb_params(dim3(static_cast<unsigned>(t * heads)),
                                                           dim3(kHead), 0, context.stream());
          ggml_cuda_kernel_launch(QsaAttnCombineKernel, comb_params, verify_partial, out, heads,
                                  kv_heads, verify_shares);
        }
      } else if (shares == 1 && (heads / kv_heads) <= 8 && t >= 4) {
        const dim3 grid(static_cast<unsigned>((t + 3) / 4), static_cast<unsigned>(kv_heads));
        const ggml_cuda_kernel_launch_params pack_params(grid, dim3(kPrefillPackWarps * 32),
                                                         kPrefillPackShared, context.stream());
        if (k->type == GGML_TYPE_Q8_0) {
          ggml_cuda_kernel_launch(
              QsaAttnPrefill4Kernel<QsaKvMode::kQ8_0>, pack_params,
              static_cast<const float*>(node->src[0]->data), static_cast<const char*>(k->data),
              static_cast<const char*>(node->src[2]->data), static_cast<std::int64_t>(k->nb[1]),
              static_cast<int>(k->ne[1]), static_cast<const std::int32_t*>(node->src[3]->data), row,
              out, heads, kv_heads, t, LlmpOpFloat(node, 4));
        } else if (k->type == GGML_TYPE_I8) {
          ggml_cuda_kernel_launch(
              QsaAttnPrefill4Kernel<QsaKvMode::kFp8>, pack_params,
              static_cast<const float*>(node->src[0]->data), static_cast<const char*>(k->data),
              static_cast<const char*>(node->src[2]->data), static_cast<std::int64_t>(k->nb[1]),
              static_cast<int>(k->ne[1]), static_cast<const std::int32_t*>(node->src[3]->data), row,
              out, heads, kv_heads, t, LlmpOpFloat(node, 4));
        } else {
          ggml_cuda_kernel_launch(
              QsaAttnPrefill4Kernel<QsaKvMode::kF16>, pack_params,
              static_cast<const float*>(node->src[0]->data), static_cast<const char*>(k->data),
              static_cast<const char*>(node->src[2]->data), static_cast<std::int64_t>(k->nb[1]),
              static_cast<int>(k->ne[1]), static_cast<const std::int32_t*>(node->src[3]->data), row,
              out, heads, kv_heads, t, LlmpOpFloat(node, 4));
        }
      } else {
        const dim3 grid =
            shares == 1
                ? dim3(static_cast<unsigned>(t), static_cast<unsigned>(kv_heads))
                : dim3(static_cast<unsigned>(static_cast<std::int64_t>(t) * kv_heads * shares));
        const bool group_le8 = (heads / kv_heads) <= 8;
        const ggml_cuda_kernel_launch_params attn_params(grid, dim3(kAttnWarps * 32), kAttnShared,
                                                         context.stream());
        const auto launch_attn = [&]<QsaKvMode kMode>() {
          if (group_le8) {
            ggml_cuda_kernel_launch(
                QsaAttnKernel<kMode, true>, attn_params,
                static_cast<const float*>(node->src[0]->data), static_cast<const char*>(k->data),
                static_cast<const char*>(node->src[2]->data), static_cast<std::int64_t>(k->nb[1]),
                static_cast<int>(k->ne[1]), static_cast<const std::int32_t*>(node->src[3]->data),
                row, out, partial, heads, kv_heads, shares, LlmpOpFloat(node, 4));
          } else {
            ggml_cuda_kernel_launch(
                QsaAttnKernel<kMode, false>, attn_params,
                static_cast<const float*>(node->src[0]->data), static_cast<const char*>(k->data),
                static_cast<const char*>(node->src[2]->data), static_cast<std::int64_t>(k->nb[1]),
                static_cast<int>(k->ne[1]), static_cast<const std::int32_t*>(node->src[3]->data),
                row, out, partial, heads, kv_heads, shares, LlmpOpFloat(node, 4));
          }
        };
        if (k->type == GGML_TYPE_Q8_0) {
          launch_attn.template operator()<QsaKvMode::kQ8_0>();
        } else if (k->type == GGML_TYPE_I8) {
          launch_attn.template operator()<QsaKvMode::kFp8>();
        } else {
          launch_attn.template operator()<QsaKvMode::kF16>();
        }
        if (shares > 1) {
          const ggml_cuda_kernel_launch_params comb_params(dim3(static_cast<unsigned>(t * heads)),
                                                           dim3(kHead), 0, context.stream());
          ggml_cuda_kernel_launch(QsaAttnCombineKernel, comb_params, partial, out, heads, kv_heads,
                                  shares);
        }
      }
    } else {
      const std::int64_t generic_items = static_cast<std::int64_t>(t) * heads * shares;
      if (k->type == GGML_TYPE_Q8_0) {
        QsaAttnGenericKernel<QsaKvMode::kQ8_0>
            <<<static_cast<unsigned>(generic_items), 32, 0, context.stream()>>>(
                static_cast<const float*>(node->src[0]->data), static_cast<const char*>(k->data),
                static_cast<const char*>(node->src[2]->data), static_cast<std::int64_t>(k->nb[1]),
                static_cast<int>(k->ne[1]), static_cast<const std::int32_t*>(node->src[3]->data),
                row, out, partial, heads, kv_heads, shares, d, LlmpOpFloat(node, 4));
      } else if (k->type == GGML_TYPE_I8) {
        QsaAttnGenericKernel<QsaKvMode::kFp8>
            <<<static_cast<unsigned>(generic_items), 32, 0, context.stream()>>>(
                static_cast<const float*>(node->src[0]->data), static_cast<const char*>(k->data),
                static_cast<const char*>(node->src[2]->data), static_cast<std::int64_t>(k->nb[1]),
                static_cast<int>(k->ne[1]), static_cast<const std::int32_t*>(node->src[3]->data),
                row, out, partial, heads, kv_heads, shares, d, LlmpOpFloat(node, 4));
      } else {
        QsaAttnGenericKernel<QsaKvMode::kF16>
            <<<static_cast<unsigned>(generic_items), 32, 0, context.stream()>>>(
                static_cast<const float*>(node->src[0]->data), static_cast<const char*>(k->data),
                static_cast<const char*>(node->src[2]->data), static_cast<std::int64_t>(k->nb[1]),
                static_cast<int>(k->ne[1]), static_cast<const std::int32_t*>(node->src[3]->data),
                row, out, partial, heads, kv_heads, shares, d, LlmpOpFloat(node, 4));
      }
      if (shares > 1) {
        QsaAttnCombineGenericKernel<<<static_cast<unsigned>(t * heads), 256, 0, context.stream()>>>(
            partial, out, heads, kv_heads, shares, d);
      }
    }
  });
}

}  // namespace llmp::kernels::ggml
