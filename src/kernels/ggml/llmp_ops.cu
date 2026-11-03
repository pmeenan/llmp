// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Llmpalooza's own kernels on GGML tensors (llmp_ops.h): MXFP8 vector
// products, dequantization, quantization and the tensor-core product's
// launch (mxfp8_cutlass.h), NVFP4 table rows, and rows of GGML's 32-value
// block types (through GGML's own dequantize.cuh and kvalues_iq4nl).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <expected>
#include <format>
#include <string>

#include "base/bytes.h"
#include "common.cuh"
#include "dequantize.cuh"
#include "kernels/device/float_formats.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/moe_cutlass.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "kernels/ggml/mxfp8_quant.cuh"

namespace llmp::kernels::ggml {
namespace {

struct SelectView {
  const unsigned char* data;
  std::uint64_t ne[4], nb[4];
};
__device__ std::uint64_t SelectOffset(const SelectView& view, const std::uint64_t ix[4]) {
  std::uint64_t offset = 0;
  for (unsigned axis = 0; axis < 4; ++axis) offset += (ix[axis] % view.ne[axis]) * view.nb[axis];
  return offset;
}
__global__ void SelectKernel(SelectView condition, SelectView yes, SelectView no,
                             unsigned char* out, std::int64_t elements, unsigned unit) {
  const std::int64_t i = std::int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  auto remaining = static_cast<std::uint64_t>(i);
  std::uint64_t ix[4];
  for (unsigned axis = 0; axis < 4; ++axis) {
    ix[axis] = remaining % yes.ne[axis];
    remaining /= yes.ne[axis];
  }
  const bool choose =
      *reinterpret_cast<const std::int32_t*>(condition.data + SelectOffset(condition, ix)) != 0;
  const auto& selected = choose ? yes : no;
  const auto* source = selected.data + SelectOffset(selected, ix);
  for (unsigned byte = 0; byte < unit; ++byte) out[i * unit + byte] = source[byte];
}

// Integer loads and stores preserve every F32 bit, including signaling NaNs.
// Every output has one writer; repeated source views need no special case.
__global__ void PrefixOverwriteKernel(const std::uint32_t* values, const std::int32_t* counts,
                                      std::uint32_t* out, std::int64_t elements, int cells,
                                      std::uint64_t cell_stride, std::uint64_t row_stride,
                                      std::uint64_t count_stride, std::uint32_t fill_bits) {
  const std::int64_t index = std::int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const auto row = static_cast<std::uint64_t>(index / cells);
  const int cell = static_cast<int>(index % cells);
  const int visible = min(max(counts[row * count_stride], 0), cells);
  out[index] = cell < visible
                   ? values[row * row_stride + static_cast<std::uint64_t>(cell) * cell_stride]
                   : fill_bits;
}

// The entire padded output is initialized. Position data is fresh at replay;
// invalid positions produce -inf rather than being cast to a large index.
template <typename Bits>
__global__ void CausalMaskKernel(const std::int32_t* positions, Bits* mask, std::int64_t elements,
                                 int cells, int first, int rows, int capacity, int window,
                                 int limit, int policy) {
  const std::int64_t index = std::int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const int row = static_cast<int>(index / cells);
  const int cell = static_cast<int>(index % cells);
  bool visible = false;
  if (row < rows) {
    const int position = positions[first + row];
    if (policy == static_cast<int>(MaskPolicy::kBlock)) {
      const std::int64_t start = positions[first];
      const std::int64_t end = start + rows;
      if (start >= 0 && end <= limit && position == start + row && cell < end) {
        const std::int64_t held = cell + ((end - 1 - cell) / capacity) * capacity;
        visible = held > position || std::int64_t{position} - held < window;
      }
    } else if (policy == static_cast<int>(MaskPolicy::kFrozen)) {
      // The latest position before the segment's first the cell holds.
      const std::int64_t start = positions[first];
      if (start >= 0 && start <= limit && position >= start && position < limit && cell < start) {
        const std::int64_t held = cell + ((start - 1 - cell) / capacity) * capacity;
        visible = window == 0 || std::int64_t{position} - held < window;
      }
    } else if (position >= 0 && position < limit) {
      if (window == 0)
        visible = cell <= position && cell < limit;
      else {
        const std::int64_t distance =
            (std::int64_t{position % capacity} + capacity - cell) % capacity;
        visible = distance < window && distance <= position;
      }
    }
  }
  constexpr Bits negative_infinity = sizeof(Bits) == 2 ? 0xFC00u : 0xFF800000u;
  mask[index] = visible ? 0 : negative_infinity;
}

using precision::E4m3x2;
using precision::E8m0;

// Explicit weight layout, independent of the selected launch schedule.
__device__ __forceinline__ std::uint64_t Mxfp8ScaleOffset(int row, int block, int blocks,
                                                          bool atoms) {
  return atoms ? moe::SfOffset(static_cast<std::uint64_t>(row), static_cast<std::uint64_t>(block),
                               static_cast<std::uint64_t>(blocks))
               : static_cast<std::uint64_t>(row) * blocks + block;
}

// Sixteen E4M3 codes as floats.
__device__ __forceinline__ void Decode16(const uint4 q, float out[16]) {
  const std::uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const float2 lo = E4m3x2(static_cast<std::uint16_t>(words[w] & 0xffffu));
    const float2 hi = E4m3x2(static_cast<std::uint16_t>(words[w] >> 16));
    out[4 * w + 0] = lo.x;
    out[4 * w + 1] = lo.y;
    out[4 * w + 2] = hi.x;
    out[4 * w + 3] = hi.y;
  }
}

// kRows output rows a warp, each row's arithmetic the one-row-a-warp
// product's: lane l takes the row's 16-code vectors l, l + 32, ...; each
// vector is half of one 32-code block, so its dot product is scaled by its
// block's scale before it joins the lane's sum; then the warp sums. A lane
// loads its vectors of x once for the warp's rows, so several columns cost
// less L1 traffic (a speculative verify's rows); the outputs do not depend
// on kRows.
//
// Launched as a programmatic dependent (PDL, as DeepSeek's llmp.vecq): the
// weights depend on no earlier kernel, so each lane's first two vectors of
// its rows are fetched into L2 while the kernel before drains; it then waits
// for that kernel before reading x, and lets the next launch once its
// weights are read. (x and y are not __restrict__: PDL and restrict are
// mutually exclusive, GGML's GGML_CUDA_RESTRICT.)
template <int kColumns, int kRows, int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    Mxfp8Gemv(const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
              const float* x, float* y, int n, int k, int x_stride, bool atoms) {
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int row0 =
      ((static_cast<int>(blockIdx.x) * kWarps) + (static_cast<int>(threadIdx.x) / 32)) * kRows;
  if (row0 >= n) {
    return;
  }
  const int rows = min(kRows, n - row0);
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const std::uint8_t* w = codes + (static_cast<std::int64_t>(row0 + min(r, rows - 1)) * k);
    for (int v = lane; v < min(k / 16, 64); v += 32) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w + (static_cast<std::int64_t>(v) * 16)));
    }
  }
  ggml_cuda_pdl_sync();
  float sum[kRows][kColumns];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      sum[r][c] = 0.0f;
    }
  }
  const int vectors = k / 16;
  for (int v = lane; v < vectors; v += 32) {
    float xs[kColumns][16];
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      const float4* xv =
          reinterpret_cast<const float4*>(x + static_cast<std::int64_t>(c) * x_stride + v * 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 a = xv[i];
        xs[c][4 * i + 0] = a.x;
        xs[c][4 * i + 1] = a.y;
        xs[c][4 * i + 2] = a.z;
        xs[c][4 * i + 3] = a.w;
      }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      // A short last group rereads its last row (not written).
      const int row = row0 + min(r, rows - 1);
      const std::uint8_t* w = codes + static_cast<std::int64_t>(row) * k;
      float wf[16];
      Decode16(*reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(v) * 16), wf);
      const float scale = E8m0(scales[Mxfp8ScaleOffset(row, v / 2, k / 32, atoms)]);
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          dot = fmaf(wf[i], xs[c][i], dot);
        }
        sum[r][c] = fmaf(dot, scale, sum[r][c]);
      }
    }
  }
  // The weights are read: the next kernel may launch (it waits for this
  // one's writes at its own ggml_cuda_pdl_sync).
  ggml_cuda_pdl_lc();
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2) {
        sum[r][c] += __shfl_xor_sync(0xffffffffu, sum[r][c], offset);
      }
      if (lane == 0 && r < rows) {
        y[static_cast<std::int64_t>(c) * n + row0 + r] = sum[r][c];
      }
    }
  }
}

// Mxfp8Gemv's wide form, for a wave's shared products of 9 to kColumns
// columns (`columns` at run time): each output's arithmetic is Mxfp8Gemv's
// (lane l takes the row's 16-code vectors l, l + 32, ..., the same 16-term
// dot product, scale and warp sum). The block stages x in shared memory a
// chunk of 32 vectors (512 values) at a time, every column, so each x value
// is read from L2 once a block rather than once a warp; each lane's 16
// values are padded to 20 floats so its four 16-byte reads do not conflict.
// Columns past `columns` repeat the last column and are not written.
constexpr int kWideLaneStride = 20;  // floats a lane's 16 values take

template <int kColumns, int kRows, int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    Mxfp8GemvWide(const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
                  const float* x, float* y, int n, int k, int x_stride, int columns, bool atoms) {
  __shared__ __align__(16) float xs[kColumns][32 * kWideLaneStride];
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int row0 =
      ((static_cast<int>(blockIdx.x) * kWarps) + (static_cast<int>(threadIdx.x) / 32)) * kRows;
  // A warp past the last row still stages x with the block.
  const bool active = row0 < n;
  const int rows = active ? min(kRows, n - row0) : 1;
  const int first = active ? row0 : 0;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const std::uint8_t* w = codes + (static_cast<std::int64_t>(first + min(r, rows - 1)) * k);
    for (int v = lane; active && v < min(k / 16, 64); v += 32) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w + (static_cast<std::int64_t>(v) * 16)));
    }
  }
  ggml_cuda_pdl_sync();
  float sum[kRows][kColumns];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      sum[r][c] = 0.0f;
    }
  }
  const int vectors = k / 16;
  for (int base = 0; base < vectors; base += 32) {
    // This chunk's codes first, in flight during the staging.
    const int v = base + lane;
    uint4 q[kRows];
    std::uint8_t sb[kRows];
    if (active && v < vectors) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const int row = row0 + min(r, rows - 1);
        q[r] = *reinterpret_cast<const uint4*>(codes + (static_cast<std::int64_t>(row) * k) +
                                               (static_cast<std::int64_t>(v) * 16));
        sb[r] = scales[Mxfp8ScaleOffset(row, v / 2, k / 32, atoms)];
      }
    }
    // Stage this chunk's vectors of every column: float4 j of the chunk is
    // value 4j..4j+3, of vector j / 4.
    const int chunk_vectors = min(32, vectors - base);
    for (int i = static_cast<int>(threadIdx.x); i < kColumns * chunk_vectors * 4;
         i += kWarps * 32) {
      const int c = i / (chunk_vectors * 4);
      const int j = i % (chunk_vectors * 4);
      const int col = min(c, columns - 1);
      const float4 a =
          *reinterpret_cast<const float4*>(x + (static_cast<std::int64_t>(col) * x_stride) +
                                           (static_cast<std::int64_t>(base) * 16) + (j * 4));
      *reinterpret_cast<float4*>(&xs[c][((j / 4) * kWideLaneStride) + ((j % 4) * 4)]) = a;
    }
    __syncthreads();
    if (active && v < vectors) {
      // Each row's weights decoded once (Decode16), then columns outer,
      // rows inner: each column's x is read from shared memory once.
      float wf[kRows][16];
      float scale[kRows];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        Decode16(q[r], wf[r]);
        scale[r] = E8m0(sb[r]);
      }
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        const float4* xv = reinterpret_cast<const float4*>(&xs[c][lane * kWideLaneStride]);
        float xc[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float4 a = xv[i];
          xc[4 * i + 0] = a.x;
          xc[4 * i + 1] = a.y;
          xc[4 * i + 2] = a.z;
          xc[4 * i + 3] = a.w;
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          float dot = 0.0f;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            dot = fmaf(wf[r][i], xc[i], dot);
          }
          sum[r][c] = fmaf(dot, scale[r], sum[r][c]);
        }
      }
    }
    __syncthreads();
  }
  ggml_cuda_pdl_lc();
  if (!active) {
    return;
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2) {
        sum[r][c] += __shfl_xor_sync(0xffffffffu, sum[r][c], offset);
      }
      if (lane == 0 && r < rows && c < columns) {
        y[static_cast<std::int64_t>(c) * n + row0 + r] = sum[r][c];
      }
    }
  }
}

// The wide form for small outputs (beta/alpha, the shared expert, the
// indexer, the router-sized products): no staging, x read through L1, each
// warp several rows. Each output's arithmetic is Mxfp8Gemv's.
template <int kColumns, int kRows, int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    Mxfp8GemvWideRows(const std::uint8_t* __restrict__ codes,
                      const std::uint8_t* __restrict__ scales, const float* x, float* y, int n,
                      int k, int x_stride, int columns, bool atoms) {
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int row0 =
      ((static_cast<int>(blockIdx.x) * kWarps) + (static_cast<int>(threadIdx.x) / 32)) * kRows;
  if (row0 >= n) {
    return;
  }
  const int rows = min(kRows, n - row0);
  ggml_cuda_pdl_sync();
  float sum[kRows][kColumns];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      sum[r][c] = 0.0f;
    }
  }
  const int vectors = k / 16;
  for (int v = lane; v < vectors; v += 32) {
    float wf[kRows][16];
    float scale[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const int row = row0 + min(r, rows - 1);
      Decode16(*reinterpret_cast<const uint4*>(codes + (static_cast<std::int64_t>(row) * k) +
                                               (static_cast<std::int64_t>(v) * 16)),
               wf[r]);
      scale[r] = E8m0(scales[Mxfp8ScaleOffset(row, v / 2, k / 32, atoms)]);
    }
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      const int col = min(c, columns - 1);
      const float4* xv = reinterpret_cast<const float4*>(
          x + (static_cast<std::int64_t>(col) * x_stride) + (v * 16));
      float xc[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 a = xv[i];
        xc[4 * i + 0] = a.x;
        xc[4 * i + 1] = a.y;
        xc[4 * i + 2] = a.z;
        xc[4 * i + 3] = a.w;
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          dot = fmaf(wf[r][i], xc[i], dot);
        }
        sum[r][c] = fmaf(dot, scale[r], sum[r][c]);
      }
    }
  }
  ggml_cuda_pdl_lc();
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2) {
        sum[r][c] += __shfl_xor_sync(0xffffffffu, sum[r][c], offset);
      }
      if (lane == 0 && r < rows && c < columns) {
        y[(static_cast<std::int64_t>(c) * n) + row0 + r] = sum[r][c];
      }
    }
  }
}

// One block per id, one thread per value.
__global__ void Nvfp4RowsKernel(const std::uint8_t* __restrict__ table, std::int64_t rows,
                                const std::int32_t* __restrict__ ids,
                                const float* __restrict__ global, float* __restrict__ out,
                                int values) {
  const int j = static_cast<int>(threadIdx.x);
  const std::int64_t i = blockIdx.x;
  const std::int32_t id = ids[i];
  float* dst = out + i * values + j;
  if (id < 0 || id >= rows) {
    *dst = 0.0f;
    return;
  }
  const int row_bytes = values / 2 + values / 16;
  const std::uint8_t* row = table + static_cast<std::int64_t>(id) * row_bytes;
  const std::uint8_t byte = row[j / 2];
  const std::uint8_t code = (j % 2 == 0) ? (byte & 0x0f) : (byte >> 4);
  const std::uint8_t scale_code = row[values / 2 + j / 16];
  const float scale = precision::Ue4m3(scale_code);
  *dst = precision::E2m1(code) * scale * global[0];
}

// One value of a 32-value block type's row (llmp.qrows.get_rows): value
// `j` of row `row`, as GGML's dequantization gives it (dequantize.cuh's
// legacy types take value pairs (i, i + 16), Q8_0's (i, i + 1); IQ4_NL's
// low nibbles are values 0-15 of its block, the high ones 16-31, through
// kvalues_iq4nl, as dequantize_iq4_nl).
template <ggml_type kType>
__device__ __forceinline__ float QRowValue(const void* row, int j) {
  const int ib = j / 32;
  const int within = j % 32;
  if constexpr (kType == GGML_TYPE_IQ4_NL) {
    const auto* b = static_cast<const block_iq4_nl*>(row) + ib;
    const std::uint8_t q = b->qs[within % 16];
    return __half2float(b->d) * static_cast<float>(kvalues_iq4nl[within < 16 ? q & 0xf : q >> 4]);
  } else if constexpr (kType == GGML_TYPE_Q8_0) {
    float2 v;
    dequantize_q8_0(row, ib, within & ~1, v);
    return (within & 1) == 0 ? v.x : v.y;
  } else {
    float2 v;
    if constexpr (kType == GGML_TYPE_Q4_0) {
      dequantize_q4_0(row, ib, within % 16, v);
    } else if constexpr (kType == GGML_TYPE_Q4_1) {
      dequantize_q4_1(row, ib, within % 16, v);
    } else if constexpr (kType == GGML_TYPE_Q5_0) {
      dequantize_q5_0(row, ib, within % 16, v);
    } else {
      dequantize_q5_1(row, ib, within % 16, v);
    }
    return within < 16 ? v.x : v.y;
  }
}

// One block per id, one thread per value.
template <ggml_type kType>
__global__ void QRowsKernel(const std::uint8_t* __restrict__ table, std::int64_t rows,
                            std::size_t row_bytes, const std::int32_t* __restrict__ ids,
                            float* __restrict__ out, int values) {
  const int j = static_cast<int>(threadIdx.x);
  const std::int64_t i = blockIdx.x;
  const std::int32_t id = ids[i];
  float* dst = out + (i * values) + j;
  if (id < 0 || id >= rows) {
    *dst = __uint_as_float(0x7fc00000u);
    return;
  }
  *dst = QRowValue<kType>(table + (static_cast<std::size_t>(id) * row_bytes), j);
}

// The better of two (value, index) candidates: the higher value, the lower
// index among equals, a NaN never (index -1 is no candidate).
struct Best {
  float value;
  int index;
};

__device__ __forceinline__ Best Better(Best a, Best b) {
  if (b.index < 0) {
    return a;
  }
  if (a.index < 0) {
    return b;
  }
  if (b.value > a.value || (b.value == a.value && b.index < a.index)) {
    return b;
  }
  return a;
}

constexpr int kArgmaxThreads = 256;

// One block a row. Each thread scans a strided part of the row, then the
// block reduces; Better is commutative and associative over non-NaN
// candidates, so the order of either step never changes the answer. With
// kProbability, a second pass sums exp(v - max) over the row (each thread
// its part in order, then the block in a fixed tree) and the row's
// probability of its highest value, 1 / sum, follows the indices.
// Rows `row_stride` floats apart (n for packed rows).
template <bool kProbability, bool kHostGreedy = false>
__global__ void __launch_bounds__(kArgmaxThreads)
    ArgmaxKernel(const float* __restrict__ x, std::int32_t* __restrict__ out, int n,
                 std::int64_t row_stride) {
  const float* row = x + static_cast<std::int64_t>(blockIdx.x) * row_stride;
  Best best{0.0f, -1};
  for (int i = static_cast<int>(threadIdx.x); i < n; i += kArgmaxThreads) {
    const float v = row[i];
    if (!isnan(v)) {
      best = Better(best, Best{v, i});
    }
  }
  __shared__ float values[kArgmaxThreads];
  __shared__ int indices[kArgmaxThreads];
  values[threadIdx.x] = best.value;
  indices[threadIdx.x] = best.index;
  __syncthreads();
  for (int stride = kArgmaxThreads / 2; stride > 0; stride /= 2) {
    if (static_cast<int>(threadIdx.x) < stride) {
      const Best other{values[threadIdx.x + stride], indices[threadIdx.x + stride]};
      best = Better(Best{values[threadIdx.x], indices[threadIdx.x]}, other);
      values[threadIdx.x] = best.value;
      indices[threadIdx.x] = best.index;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    // A row of NaN gives 0, never -1: the index feeds unchecked row
    // lookups (the Markov head's, the verify's embedding rows).
    out[blockIdx.x] = (kHostGreedy && isnan(row[0])) || indices[0] < 0 ? 0 : indices[0];
  }
  if constexpr (kProbability) {
    const bool none = indices[0] < 0;
    const float top = values[0];
    __syncthreads();
    float sum = 0.0f;
    if (!none) {
      for (int i = static_cast<int>(threadIdx.x); i < n; i += kArgmaxThreads) {
        const float v = row[i];
        if (!isnan(v)) {
          sum += expf(v - top);
        }
      }
    }
    values[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = kArgmaxThreads / 2; stride > 0; stride /= 2) {
      if (static_cast<int>(threadIdx.x) < stride) {
        values[threadIdx.x] += values[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      const float p = none || !(values[0] > 0.0f) ? 0.0f : 1.0f / values[0];
      out[gridDim.x + blockIdx.x] = __float_as_int(p);
    }
  }
}

// Thirty-two values of row `x` from `at` as floats.
__device__ __forceinline__ void Load32(const float* x, float v[32]) {
  const auto* p = reinterpret_cast<const float4*>(x);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float4 f = p[i];
    v[(4 * i) + 0] = f.x;
    v[(4 * i) + 1] = f.y;
    v[(4 * i) + 2] = f.z;
    v[(4 * i) + 3] = f.w;
  }
}
__device__ __forceinline__ void Load32(const __nv_bfloat16* x, float v[32]) {
  const auto* p = reinterpret_cast<const uint4*>(x);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 q = p[i];
    const std::uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      v[(8 * i) + (2 * w) + 0] = __uint_as_float(words[w] << 16U);
      v[(8 * i) + (2 * w) + 1] = __uint_as_float(words[w] & 0xffff0000U);
    }
  }
}

// One 32-value block a thread (rows past `rows`, up to the scale atoms'
// padding, write a zero scale): its E8M0 scale and 32 E4M3 codes.
template <typename T>
__global__ void Mxfp8QuantizeKernel(const T* __restrict__ x, std::int64_t x_stride,
                                    std::uint8_t* __restrict__ codes,
                                    std::uint8_t* __restrict__ scales, int k, int rows,
                                    std::int64_t items) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= items) {
    return;
  }
  const int blocks = k / 32;
  const auto r = static_cast<int>(i / blocks);
  const auto b = static_cast<int>(i % blocks);
  const std::uint64_t at =
      moe::SfOffset(static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(b),
                    static_cast<std::uint64_t>(blocks));
  if (r >= rows) {
    scales[at] = 0;
    return;
  }
  float v[32];
  Load32(x + (static_cast<std::int64_t>(r) * x_stride) + (b * 32), v);
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    amax = fmaxf(amax, fabsf(v[j]));
  }
  const std::uint32_t e = mxfp8::ScaleCode(amax);
  const float inverse = mxfp8::InverseScale(e);
  std::uint32_t packed[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    packed[j] =
        mxfp8::Pack4(v[(4 * j) + 0], v[(4 * j) + 1], v[(4 * j) + 2], v[(4 * j) + 3], inverse);
  }
  auto* out = reinterpret_cast<uint4*>(codes + (static_cast<std::int64_t>(r) * k) + (b * 32));
  out[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  out[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
  scales[at] = static_cast<std::uint8_t>(e);
}

// One scale a thread: row r's block b to its swizzled place (zero for the
// padding rows).
__global__ void Mxfp8SwizzleKernel(const std::uint8_t* __restrict__ in,
                                   std::uint8_t* __restrict__ out, int n, int blocks,
                                   std::int64_t items) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= items) {
    return;
  }
  const auto r = static_cast<int>(i / blocks);
  const auto b = static_cast<int>(i % blocks);
  out[moe::SfOffset(static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(b),
                    static_cast<std::uint64_t>(blocks))] = r < n ? in[i] : 0;
}

template <int kColumns, int kRows, int kWarps>
void LaunchGemvSchedule(const ggml_tensor* node, cudaStream_t stream) {
  const ggml_tensor* codes = node->src[0];
  const ggml_tensor* x = node->src[2];
  const int n = static_cast<int>(codes->ne[1]);
  const int k = static_cast<int>(codes->ne[0]);
  const int per_block = kWarps * kRows;
  const dim3 grid(static_cast<unsigned>((n + (per_block - 1)) / per_block));
  ggml_cuda_kernel_launch(Mxfp8Gemv<kColumns, kRows, kWarps>,
                          ggml_cuda_kernel_launch_params(grid, dim3(kWarps * 32), 0, stream),
                          static_cast<const std::uint8_t*>(codes->data),
                          static_cast<const std::uint8_t*>(node->src[1]->data),
                          static_cast<const float*>(x->data), static_cast<float*>(node->data), n, k,
                          static_cast<int>(x->nb[1] / sizeof(float)), LlmpOpInt(node, 0) == 1);
}

template <int kColumns, int kRows, int kWarps, typename K>
void LaunchGemvWideKernel(K kernel, const ggml_tensor* node, cudaStream_t stream) {
  const ggml_tensor* codes = node->src[0];
  const ggml_tensor* x = node->src[2];
  const int n = static_cast<int>(codes->ne[1]);
  const int k = static_cast<int>(codes->ne[0]);
  const int per_block = kWarps * kRows;
  const dim3 grid(static_cast<unsigned>((n + (per_block - 1)) / per_block));
  ggml_cuda_kernel_launch(
      kernel, ggml_cuda_kernel_launch_params(grid, dim3(kWarps * 32), 0, stream),
      static_cast<const std::uint8_t*>(codes->data),
      static_cast<const std::uint8_t*>(node->src[1]->data), static_cast<const float*>(x->data),
      static_cast<float*>(node->data), n, k, static_cast<int>(x->nb[1] / sizeof(float)),
      static_cast<int>(x->ne[1]), LlmpOpInt(node, 0) == 1);
}

// 9 to 16 columns: a wave's shared products. Measured on GB10 (16 columns,
// a microbenchmark of every shape): wide outputs stage x a block, 2 rows a
// warp (n of 4096 or more 16 warps); small ones read x through L1, 4 rows
// a warp, and the 48-row beta/alpha one row a warp for enough CTAs.
template <int kColumns>
void LaunchGemvWideColumns(const ggml_tensor* node, cudaStream_t stream) {
  const auto n = node->src[0]->ne[1];
  if (n >= 4096) {
    LaunchGemvWideKernel<kColumns, 2, 16>(Mxfp8GemvWide<kColumns, 2, 16>, node, stream);
  } else if (n >= 2048) {
    LaunchGemvWideKernel<kColumns, 2, 8>(Mxfp8GemvWide<kColumns, 2, 8>, node, stream);
  } else if (n >= 256) {
    LaunchGemvWideKernel<kColumns, 4, 4>(Mxfp8GemvWideRows<kColumns, 4, 4>, node, stream);
  } else {
    LaunchGemvWideKernel<kColumns, 1, 4>(Mxfp8GemvWideRows<kColumns, 1, 4>, node, stream);
  }
}

template <int kColumns>
void LaunchGemv(const ggml_tensor* node, cudaStream_t stream, Mxfp8VecSchedule schedule) {
  switch (schedule) {
    case Mxfp8VecSchedule::kRows1Warps4:
      LaunchGemvSchedule<kColumns, 1, 4>(node, stream);
      return;
    case Mxfp8VecSchedule::kRows2Warps4:
      LaunchGemvSchedule<kColumns, 2, 4>(node, stream);
      return;
    case Mxfp8VecSchedule::kRows4Warps4:
      LaunchGemvSchedule<kColumns, 4, 4>(node, stream);
      return;
    default:
      break;
  }
  constexpr int kRows = kColumns == 1 ? 1 : (kColumns <= 4 ? 4 : 2);
  LaunchGemvSchedule<kColumns, kRows, 8>(node, stream);
}

}  // namespace

std::expected<void, KernelFailure> RunMxfp8MulMatVec(LaunchContext& launch, ggml_tensor* node,
                                                     Mxfp8VecSchedule schedule) {
  if (auto checked = CheckMxfp8MulMatVec(node, schedule); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node, schedule](ggml_backend_cuda_context& context) {
    cudaStream_t stream = context.stream();
    switch (node->src[2]->ne[1]) {
      case 1:
        LaunchGemv<1>(node, stream, schedule);
        break;
      case 2:
        LaunchGemv<2>(node, stream, schedule);
        break;
      case 3:
        LaunchGemv<3>(node, stream, schedule);
        break;
      case 4:
        LaunchGemv<4>(node, stream, schedule);
        break;
      case 5:
        LaunchGemv<5>(node, stream, schedule);
        break;
      case 6:
        LaunchGemv<6>(node, stream, schedule);
        break;
      case 7:
        LaunchGemv<7>(node, stream, schedule);
        break;
      case 8:
        LaunchGemv<8>(node, stream, schedule);
        break;
      default:
        if (node->src[2]->ne[1] <= 12) {
          LaunchGemvWideColumns<12>(node, stream);
        } else {
          LaunchGemvWideColumns<16>(node, stream);
        }
        break;
    }
  });
}

std::expected<void, KernelFailure> RunArgmax(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckArgmax(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const auto stride = static_cast<std::int64_t>(x->nb[1] / sizeof(float));
    if (LlmpOpInt(node, 0) == 1) {
      ArgmaxKernel<true><<<static_cast<unsigned>(x->ne[1]), kArgmaxThreads, 0, context.stream()>>>(
          static_cast<const float*>(x->data), static_cast<std::int32_t*>(node->data),
          static_cast<int>(x->ne[0]), stride);
    } else if (LlmpOpInt(node, 1) == static_cast<std::int32_t>(ArgmaxFlavor::kHostGreedy)) {
      ArgmaxKernel<false, true>
          <<<static_cast<unsigned>(x->ne[1]), kArgmaxThreads, 0, context.stream()>>>(
              static_cast<const float*>(x->data), static_cast<std::int32_t*>(node->data),
              static_cast<int>(x->ne[0]), stride);
    } else {
      ArgmaxKernel<false><<<static_cast<unsigned>(x->ne[1]), kArgmaxThreads, 0, context.stream()>>>(
          static_cast<const float*>(x->data), static_cast<std::int32_t*>(node->data),
          static_cast<int>(x->ne[0]), stride);
    }
  });
}

std::expected<void, KernelFailure> RunNvfp4Rows(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckNvfp4Rows(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* table = node->src[0];
    const int values = static_cast<int>(node->ne[0]);
    const unsigned ids = static_cast<unsigned>(node->src[1]->ne[0]);
    Nvfp4RowsKernel<<<ids, static_cast<unsigned>(values), 0, context.stream()>>>(
        static_cast<const std::uint8_t*>(table->data), table->ne[1],
        static_cast<const std::int32_t*>(node->src[1]->data),
        static_cast<const float*>(node->src[2]->data), static_cast<float*>(node->data), values);
  });
}

std::expected<void, KernelFailure> RunQRows(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckQRows(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* table = node->src[0];
    const int values = static_cast<int>(node->ne[0]);
    const auto ids = static_cast<unsigned>(node->src[1]->ne[0]);
    const auto* bytes = static_cast<const std::uint8_t*>(table->data);
    const auto* id = static_cast<const std::int32_t*>(node->src[1]->data);
    auto* out = static_cast<float*>(node->data);
    const auto threads = static_cast<unsigned>(values);
    cudaStream_t stream = context.stream();
    switch (table->type) {
      case GGML_TYPE_Q4_0:
        QRowsKernel<GGML_TYPE_Q4_0>
            <<<ids, threads, 0, stream>>>(bytes, table->ne[1], table->nb[1], id, out, values);
        break;
      case GGML_TYPE_Q4_1:
        QRowsKernel<GGML_TYPE_Q4_1>
            <<<ids, threads, 0, stream>>>(bytes, table->ne[1], table->nb[1], id, out, values);
        break;
      case GGML_TYPE_Q5_0:
        QRowsKernel<GGML_TYPE_Q5_0>
            <<<ids, threads, 0, stream>>>(bytes, table->ne[1], table->nb[1], id, out, values);
        break;
      case GGML_TYPE_Q5_1:
        QRowsKernel<GGML_TYPE_Q5_1>
            <<<ids, threads, 0, stream>>>(bytes, table->ne[1], table->nb[1], id, out, values);
        break;
      case GGML_TYPE_Q8_0:
        QRowsKernel<GGML_TYPE_Q8_0>
            <<<ids, threads, 0, stream>>>(bytes, table->ne[1], table->nb[1], id, out, values);
        break;
      default:  // IQ4_NL (CheckQRows admits no other type)
        QRowsKernel<GGML_TYPE_IQ4_NL>
            <<<ids, threads, 0, stream>>>(bytes, table->ne[1], table->nb[1], id, out, values);
        break;
    }
  });
}

std::expected<void, KernelFailure> RunMxfp8Quantize(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMxfp8Quantize(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const int k = LlmpOpInt(node, 0);
    const int rows = LlmpOpInt(node, 1);
    const mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(k),
                                   .rows = static_cast<std::uint64_t>(rows)};
    auto* base = static_cast<std::uint8_t*>(node->data);
    const std::int64_t items = static_cast<std::int64_t>(mxfp8::PaddedRows(layout.rows)) * (k / 32);
    constexpr int kThreads = 256;
    const auto grid = static_cast<unsigned>((items + kThreads - 1) / kThreads);
    const auto stride = static_cast<std::int64_t>(x->nb[1] / ggml_type_size(x->type));
    if (x->type == GGML_TYPE_BF16) {
      Mxfp8QuantizeKernel<<<grid, kThreads, 0, context.stream()>>>(
          static_cast<const __nv_bfloat16*>(x->data), stride, base + layout.codes(),
          base + layout.scales(), k, rows, items);
    } else {
      Mxfp8QuantizeKernel<<<grid, kThreads, 0, context.stream()>>>(
          static_cast<const float*>(x->data), stride, base + layout.codes(), base + layout.scales(),
          k, rows, items);
    }
  });
}

std::expected<void, KernelFailure> RunMxfp8Swizzle(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMxfp8Swizzle(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const int n = LlmpOpInt(node, 0);
    const int blocks = LlmpOpInt(node, 1) / 32;
    const std::int64_t items =
        static_cast<std::int64_t>(mxfp8::PaddedRows(static_cast<std::uint64_t>(n))) * blocks;
    constexpr int kThreads = 256;
    Mxfp8SwizzleKernel<<<static_cast<unsigned>((items + kThreads - 1) / kThreads), kThreads, 0,
                         context.stream()>>>(static_cast<const std::uint8_t*>(node->src[0]->data),
                                             static_cast<std::uint8_t*>(node->data), n, blocks,
                                             items);
  });
}

namespace {

mxfp8::Gemm Mxfp8GemmOf(const ggml_tensor* node) {
  const int k = LlmpOpInt(node, 0);
  const int t = LlmpOpInt(node, 2);
  const mxfp8::RowsLayout a{.k = static_cast<std::uint64_t>(k),
                            .rows = static_cast<std::uint64_t>(t)};
  const auto* base = static_cast<const std::uint8_t*>(node->src[0]->data);
  return {.m = t,
          .n = LlmpOpInt(node, 1),
          .k = k,
          .a = base + a.codes(),
          .a_scales = base + a.scales(),
          .b = node->src[1]->data,
          .b_scales = node->src[2]->data,
          .d = node->data,
          .bf16 = node->type == GGML_TYPE_BF16};
}

}  // namespace

std::expected<std::uint64_t, KernelFailure> PlanMxfp8Gemm(const LaunchContext& launch,
                                                          const ggml_tensor* node) {
  if (auto checked = CheckMxfp8Gemm(node); !checked) {
    return std::unexpected(checked.error());
  }
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (device.cc != GGML_CUDA_CC_DGX_SPARK || !mxfp8::Available()) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kRejected,
                      .detail = "the MXFP8 product runs on a compute capability 12.1 device only"});
  }
  return static_cast<std::uint64_t>(mxfp8::Scratch(Mxfp8GemmOf(node), device.nsm));
}

std::expected<void, KernelFailure> RunMxfp8Gemm(LaunchContext& launch, ggml_tensor* node) {
  auto scratch = PlanMxfp8Gemm(launch, node);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  const int sms = ggml_cuda_info().devices[launch.device()].nsm;
  int status = 0;
  auto ran = launch.Run(base::Bytes(*scratch), [&](ggml_backend_cuda_context& context) {
    mxfp8::Gemm gemm = Mxfp8GemmOf(node);
    if (*scratch > 0) {
      ggml_cuda_pool_alloc<std::uint8_t> pool(context.pool(), *scratch);
      gemm.scratch = pool.get();
      status = mxfp8::Run(gemm, sms, context.stream());
    } else {
      status = mxfp8::Run(gemm, sms, context.stream());
    }
    if (status < 0) {
      // Work may be queued: recorded for LaunchContext::End, which faults.
      const std::string what =
          std::format("the CUTLASS MXFP8 product failed after queuing (status {})", -status - 1);
      ggml_cuda_error("mxfp8::Run", __func__, __FILE__, __LINE__, what.c_str());
    }
  });
  if (!ran) {
    return ran;
  }
  if (status > 0) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = std::format("CUTLASS refused the MXFP8 product (status {})", status - 1)});
  }
  return {};
}

std::expected<void, KernelFailure> RunSelect(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSelect(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const auto view = [](const ggml_tensor* t) {
      SelectView out{};
      out.data = static_cast<const unsigned char*>(t->data);
      for (unsigned axis = 0; axis < 4; ++axis) {
        out.ne[axis] = static_cast<std::uint64_t>(t->ne[axis]);
        out.nb[axis] = t->nb[axis];
      }
      return out;
    };
    const auto elements = ggml_nelements(node);
    constexpr unsigned threads = 256;
    SelectKernel<<<static_cast<unsigned>((elements + threads - 1) / threads), threads, 0,
                   context.stream()>>>(view(node->src[0]), view(node->src[1]), view(node->src[2]),
                                       static_cast<unsigned char*>(node->data), elements,
                                       static_cast<unsigned>(ggml_type_size(node->type)));
  });
}

std::expected<void, KernelFailure> RunPrefixOverwrite(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckPrefixOverwrite(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const auto elements = ggml_nelements(node);
    constexpr int threads = 256;
    const ggml_tensor* values = node->src[0];
    const ggml_tensor* counts = node->src[1];
    PrefixOverwriteKernel<<<static_cast<unsigned>((elements + threads - 1) / threads), threads, 0,
                            context.stream()>>>(
        static_cast<const std::uint32_t*>(values->data),
        static_cast<const std::int32_t*>(counts->data), static_cast<std::uint32_t*>(node->data),
        elements, static_cast<int>(node->ne[0]), values->nb[0] / 4, values->nb[1] / 4,
        counts->nb[0] / 4, static_cast<std::uint32_t>(LlmpOpInt(node, 0)));
  });
}

std::expected<void, KernelFailure> RunCausalMask(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckCausalMask(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const auto elements = ggml_nelements(node);
    constexpr int threads = 256;
    const auto queue = [&]<typename Bits>() {
      CausalMaskKernel<<<static_cast<unsigned>((elements + threads - 1) / threads), threads, 0,
                         context.stream()>>>(
          static_cast<const std::int32_t*>(node->src[0]->data), static_cast<Bits*>(node->data),
          elements, static_cast<int>(node->ne[0]), LlmpOpInt(node, 0), LlmpOpInt(node, 1),
          LlmpOpInt(node, 2), LlmpOpInt(node, 3), LlmpOpInt(node, 4), LlmpOpInt(node, 6));
    };
    if (node->type == GGML_TYPE_F16)
      queue.template operator()<std::uint16_t>();
    else
      queue.template operator()<std::uint32_t>();
  });
}

}  // namespace llmp::kernels::ggml
