// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Llmpalooza's own kernels on GGML tensors (llmp_ops.h): MXFP8 vector
// products, dequantization, quantization and the tensor-core product's
// launch (mxfp8_cutlass.h), NVFP4 table rows, and rows of GGML's 32-value
// block types (through GGML's own dequantize.cuh and kvalues_iq4nl).

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <mutex>
#include <string>

#include "base/bytes.h"
#include "common.cuh"
#include "dequantize.cuh"
#include "execution/registry.h"
#include "kernels/device/device_features.cuh"
#include "kernels/device/float_formats.cuh"
#include "kernels/device/sample_rows.cuh"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/moe_cutlass.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "kernels/ggml/mxfp8_quant.cuh"

#include "kernels/ggml/llmp_ops_common.cuh"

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

// One thread an output element, consecutive threads consecutive cells: an
// integer load preserves every F32 bit. Distances are formed in 64 bits, so
// no position pair wraps into the table.
__global__ void RelativeBiasKernel(const std::uint32_t* table, const std::int32_t* q_pos,
                                   const std::int32_t* cell_pos, std::uint32_t* out,
                                   std::int64_t elements, int cells, int rows, int distances,
                                   std::uint64_t distance_stride, std::uint64_t head_stride,
                                   std::uint64_t row_stride, std::uint64_t q_stride,
                                   std::uint64_t cell_stride) {
  const std::int64_t index = std::int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const int cell = static_cast<int>(index % cells);
  const std::int64_t rest = index / cells;
  const int row = static_cast<int>(rest % rows);
  const auto head = static_cast<std::uint64_t>(rest / rows);
  const std::int32_t at = cell_pos[static_cast<std::uint64_t>(cell) * cell_stride];
  const std::int64_t d =
      std::int64_t{q_pos[static_cast<std::uint64_t>(row) * q_stride]} - std::int64_t{at};
  out[index] = at >= 0 && d >= 0 && d < distances
                   ? table[static_cast<std::uint64_t>(d) * distance_stride + head * head_stride +
                           static_cast<std::uint64_t>(row) * row_stride]
                   : 0U;
}

template <typename T>
__device__ __forceinline__ float FwhtLoad(T v) {
  return v;
}

template <>
__device__ __forceinline__ float FwhtLoad<half>(half v) {
  return __half2float(v);
}

template <int B, typename T>
__global__ void FwhtSmallKernel(const T* __restrict__ src, float* __restrict__ dst,
                                const float* __restrict__ signs, std::int64_t n_chunks, int n_blk,
                                float scale, bool signs_after) {
  constexpr int kChunksPerWarp = 32 / B;
  const int lane = threadIdx.x;
  const int chunk_in_warp = lane / B;
  const int elem = lane % B;
  const std::int64_t c =
      (std::int64_t{blockIdx.x} * blockDim.y + threadIdx.y) * kChunksPerWarp + chunk_in_warp;
  const bool valid = c < n_chunks;
  const float* signs_row = (signs != nullptr && valid) ? signs + (c % n_blk) * B : nullptr;
  float val = 0.0f;
  if (valid) {
    val = FwhtLoad(src[c * B + elem]) * scale;
    if (signs_row != nullptr && !signs_after) val *= signs_row[elem];
  }
#pragma unroll
  for (int h = 1; h < B; h *= 2) {
    const float val2 = __shfl_xor_sync(0xFFFFFFFFU, val, h, B);
    val = (elem & h) == 0 ? val + val2 : val2 - val;
  }
  if (valid) {
    if (signs_row != nullptr && signs_after) val *= signs_row[elem];
    dst[c * B + elem] = val;
  }
}

template <int B, typename T>
__launch_bounds__(128, 1) __global__
    void FwhtWarpKernel(const T* __restrict__ src, float* __restrict__ dst,
                        const float* __restrict__ signs, std::int64_t n_chunks, int n_blk,
                        float scale, bool signs_after) {
  const std::int64_t c = std::int64_t{blockIdx.x} * blockDim.y + threadIdx.y;
  if (c >= n_chunks) return;
  src += c * B;
  dst += c * B;
  const float* signs_row = signs != nullptr ? signs + (c % n_blk) * B : nullptr;
  constexpr int kElW = B / 32;
  float reg[kElW];
  const int lane = threadIdx.x;
#pragma unroll
  for (int i = 0; i < kElW; ++i) {
    float v = FwhtLoad(src[i * 32 + lane]) * scale;
    if (signs_row != nullptr && !signs_after) v *= signs_row[i * 32 + lane];
    reg[i] = v;
  }
#pragma unroll
  for (int h = 1; h < 32; h *= 2) {
#pragma unroll
    for (int j = 0; j < kElW; ++j) {
      const float val = reg[j];
      const float val2 = __shfl_xor_sync(0xFFFFFFFFU, val, h, 32);
      reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
    }
  }
#pragma unroll
  for (int h = 32; h < B; h *= 2) {
    const int step = h / 32;
#pragma unroll
    for (int j = 0; j < kElW; j += 2 * step) {
#pragma unroll
      for (int k = 0; k < step; ++k) {
        const float x = reg[j + k];
        const float y = reg[j + k + step];
        reg[j + k] = x + y;
        reg[j + k + step] = x - y;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < kElW; ++i) {
    float v = reg[i];
    if (signs_row != nullptr && signs_after) v *= signs_row[i * 32 + lane];
    dst[i * 32 + lane] = v;
  }
}

template <typename T>
__launch_bounds__(256, 1) __global__
    void FwhtBlockKernel(const T* __restrict__ src, float* __restrict__ dst,
                         const float* __restrict__ signs, int block, std::int64_t n_chunks,
                         int n_blk, float scale, bool signs_after) {
  constexpr int kThreads = 256;
  extern __shared__ float s[];
  const std::int64_t c = blockIdx.x;
  if (c >= n_chunks) return;
  src += c * block;
  dst += c * block;
  const float* signs_row = signs != nullptr ? signs + (c % n_blk) * block : nullptr;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  for (int idx = tid; idx < block; idx += kThreads) {
    float val = FwhtLoad(src[idx]) * scale;
    if (signs_row != nullptr && !signs_after) val *= signs_row[idx];
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
      const float val2 = __shfl_xor_sync(0xFFFFFFFFU, val, h, 32);
      val = (lane & h) == 0 ? val + val2 : val2 - val;
    }
    s[idx] = val;
  }
  __syncthreads();
#pragma unroll 1
  for (int h = 32; h < block; h *= 2) {
    for (int idx = tid; idx < block / 2; idx += kThreads) {
      const int j = ((idx / h) * 2 * h) + (idx % h);
      const float x = s[j];
      const float y = s[j + h];
      s[j] = x + y;
      s[j + h] = x - y;
    }
    __syncthreads();
  }
  for (int i = tid; i < block; i += kThreads) {
    float v = s[i];
    if (signs_row != nullptr && signs_after) v *= signs_row[i];
    dst[i] = v;
  }
}

template <int B, typename T>
void LaunchFwhtSmall(cudaStream_t stream, const T* src, float* dst, const float* signs,
                     std::int64_t n_chunks, int n_blk, float scale, bool signs_after) {
  constexpr int kChunksPerBlock = 4 * (32 / B);
  const dim3 grid(static_cast<unsigned>((n_chunks + kChunksPerBlock - 1) / kChunksPerBlock), 1, 1);
  const dim3 threads(32, 4, 1);
  FwhtSmallKernel<B, T>
      <<<grid, threads, 0, stream>>>(src, dst, signs, n_chunks, n_blk, scale, signs_after);
}

template <int B, typename T>
void LaunchFwhtWarp(cudaStream_t stream, const T* src, float* dst, const float* signs,
                    std::int64_t n_chunks, int n_blk, float scale, bool signs_after) {
  const dim3 grid(static_cast<unsigned>((n_chunks + 3) / 4), 1, 1);
  const dim3 threads(32, 4, 1);
  FwhtWarpKernel<B, T>
      <<<grid, threads, 0, stream>>>(src, dst, signs, n_chunks, n_blk, scale, signs_after);
}

template <typename T>
void LaunchFwhtTyped(cudaStream_t stream, const T* src, float* dst, const float* signs, int block,
                     std::int64_t n_chunks, int n_blk, float scale, bool signs_after) {
  if (block >= 512) {
    const dim3 grid(static_cast<unsigned>(n_chunks), 1, 1);
    const dim3 threads(256, 1, 1);
    const std::size_t smem = static_cast<std::size_t>(block) * sizeof(float);
    FwhtBlockKernel<T><<<grid, threads, smem, stream>>>(src, dst, signs, block, n_chunks, n_blk,
                                                        scale, signs_after);
    return;
  }
  switch (block) {
    case 1:
      LaunchFwhtSmall<1, T>(stream, src, dst, signs, n_chunks, n_blk, scale, signs_after);
      break;
    case 2:
      LaunchFwhtSmall<2, T>(stream, src, dst, signs, n_chunks, n_blk, scale, signs_after);
      break;
    case 4:
      LaunchFwhtSmall<4, T>(stream, src, dst, signs, n_chunks, n_blk, scale, signs_after);
      break;
    case 8:
      LaunchFwhtSmall<8, T>(stream, src, dst, signs, n_chunks, n_blk, scale, signs_after);
      break;
    case 16:
      LaunchFwhtSmall<16, T>(stream, src, dst, signs, n_chunks, n_blk, scale, signs_after);
      break;
    case 32:
      LaunchFwhtWarp<32, T>(stream, src, dst, signs, n_chunks, n_blk, scale, signs_after);
      break;
    case 64:
      LaunchFwhtWarp<64, T>(stream, src, dst, signs, n_chunks, n_blk, scale, signs_after);
      break;
    case 128:
      LaunchFwhtWarp<128, T>(stream, src, dst, signs, n_chunks, n_blk, scale, signs_after);
      break;
    case 256:
      LaunchFwhtWarp<256, T>(stream, src, dst, signs, n_chunks, n_blk, scale, signs_after);
      break;
    default:
      break;
  }
}

__global__ void SwiGluSoftcapKernel(const float* __restrict__ gate, const float* __restrict__ up,
                                    float* __restrict__ out, std::int64_t elements, int n0, int n1,
                                    int n2, std::uint64_t g0, std::uint64_t g1, std::uint64_t g2,
                                    std::uint64_t g3, std::uint64_t u0, std::uint64_t u1,
                                    std::uint64_t u2, std::uint64_t u3, float gate_cap,
                                    float inv_gate_cap, float up_cap, float inv_up_cap) {
  const std::int64_t idx = std::int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (idx >= elements) return;
  const std::uint64_t i0 = static_cast<std::uint64_t>(idx % n0);
  std::int64_t rem = idx / n0;
  const std::uint64_t i1 = static_cast<std::uint64_t>(rem % n1);
  rem /= n1;
  const std::uint64_t i2 = static_cast<std::uint64_t>(rem % n2);
  const std::uint64_t i3 = static_cast<std::uint64_t>(rem / n2);
  const float gv = gate[i0 * g0 + i1 * g1 + i2 * g2 + i3 * g3];
  const float uv = up[i0 * u0 + i1 * u1 + i2 * u2 + i3 * u3];
  const float sig = 1.0f / (1.0f + expf(-gv));
  const float gc = gate_cap * tanhf(gv * inv_gate_cap);
  const float uc = up_cap * tanhf(uv * inv_up_cap);
  out[idx] = (gc * sig) * uc;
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
        visible = held > position || window == 0 || std::int64_t{position} - held < window;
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

struct alignas(32) Mxfp8Block32 {
  std::uint32_t w[8];
};

__device__ __forceinline__ Mxfp8Block32 LoadMxfp8Block32(const std::uint8_t* ptr, bool aligned32) {
  Mxfp8Block32 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  if (aligned32) {
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(out.w[0]), "=r"(out.w[1]), "=r"(out.w[2]), "=r"(out.w[3]), "=r"(out.w[4]),
          "=r"(out.w[5]), "=r"(out.w[6]), "=r"(out.w[7])
        : "l"(ptr));
    return out;
  }
#else
  (void)aligned32;
#endif
  const auto* p = reinterpret_cast<const uint4*>(ptr);
  const uint4 a = p[0];
  const uint4 b = p[1];
  out.w[0] = a.x;
  out.w[1] = a.y;
  out.w[2] = a.z;
  out.w[3] = a.w;
  out.w[4] = b.x;
  out.w[5] = b.y;
  out.w[6] = b.z;
  out.w[7] = b.w;
  return out;
}

// kRows output rows a warp, each row's arithmetic the one-row-a-warp
// product's: lane l takes the row's 32-code MXFP8 blocks l, l + 32, ...; each
// 32-byte block has one E8m0 scale, so its 32-term dot product is scaled once
// before it joins the lane's sum; then the warp sums. A lane loads its vectors
// of x once for the warp's rows, so several columns cost less L1 traffic (a
// speculative verify's rows); the outputs do not depend on kRows or kColumns.
//
// Launched as a programmatic dependent (PDL, as DeepSeek's llmp.vecq): the
// weights depend on no earlier kernel, so each lane's first 32-byte block of
// its rows is loaded into registers while the kernel before drains; it then
// waits for that kernel before reading x, and lets the next launch once its
// weights are read. (x and y are not __restrict__: PDL and restrict are
// mutually exclusive, GGML's GGML_CUDA_RESTRICT.)
template <int kColumns, int kRows, int kWarps>
__device__ __forceinline__ void Mxfp8GemvBody(const std::uint8_t* codes, const std::uint8_t* scales,
                                              const float* x, float* y, int n, int k, int x_stride,
                                              bool atoms, int row0) {
  const int lane = static_cast<int>(threadIdx.x) % 32;
  if (row0 >= n) {
    return;
  }
  const int rows = min(kRows, n - row0);
  const int blocks = k / 32;
  const bool aligned32 = (reinterpret_cast<std::uintptr_t>(codes) & 31U) == 0U;
  // Overlap pass-0 weight L2 prefetch with predecessor tail without issuing
  // LDG before ACQBULK (RE-069 / pdl_audit.py).
  if (lane < blocks && (lane & 3) == 0) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const int row = row0 + min(r, rows - 1);
      const std::uint8_t* w = codes + (static_cast<std::int64_t>(row) * k);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w + (static_cast<std::int64_t>(lane) * 32)));
      if (lane == 0) {
        asm volatile(
            "prefetch.global.L2 [%0];" ::"l"(scales + Mxfp8ScaleOffset(row, 0, blocks, atoms)));
      }
    }
  }
  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");
  Mxfp8Block32 cur_q[kRows];
  std::uint8_t cur_s[kRows];
  if (lane < blocks) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      // A short last group rereads its last row (not written).
      const int row = row0 + min(r, rows - 1);
      const std::uint8_t* w = codes + (static_cast<std::int64_t>(row) * k);
      cur_q[r] = LoadMxfp8Block32(w + (static_cast<std::int64_t>(lane) * 32), aligned32);
      cur_s[r] = scales[Mxfp8ScaleOffset(row, lane, blocks, atoms)];
    }
  }
  float sum[kRows][kColumns];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      sum[r][c] = 0.0f;
    }
  }
  for (int b = lane; b < blocks; b += 32) {
    const int next_b = b + 32;
    if constexpr (kRows <= 2 && kColumns <= 4) {
      Mxfp8Block32 nxt_q[kRows];
      std::uint8_t nxt_s[kRows];
      if (next_b < blocks) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const int row = row0 + min(r, rows - 1);
          const std::uint8_t* w = codes + (static_cast<std::int64_t>(row) * k);
          nxt_q[r] = LoadMxfp8Block32(w + (static_cast<std::int64_t>(next_b) * 32), aligned32);
          nxt_s[r] = scales[Mxfp8ScaleOffset(row, next_b, blocks, atoms)];
        }
      }
      float dot[kRows][kColumns];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
          dot[r][c] = 0.0f;
        }
      }
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        float4 xq[kColumns];
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
          const float4* xv = reinterpret_cast<const float4*>(
              x + (static_cast<std::int64_t>(c) * x_stride) + (b * 32));
          xq[c] = xv[q];
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const std::uint32_t word = cur_q[r].w[q];
          const float2 lo = E4m3x2(static_cast<std::uint16_t>(word & 0xffffu));
          const float2 hi = E4m3x2(static_cast<std::uint16_t>(word >> 16));
#pragma unroll
          for (int c = 0; c < kColumns; ++c) {
            dot[r][c] = fmaf(lo.x, xq[c].x, dot[r][c]);
            dot[r][c] = fmaf(lo.y, xq[c].y, dot[r][c]);
            dot[r][c] = fmaf(hi.x, xq[c].z, dot[r][c]);
            dot[r][c] = fmaf(hi.y, xq[c].w, dot[r][c]);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const float scale = E8m0(cur_s[r]);
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
          sum[r][c] = fmaf(dot[r][c], scale, sum[r][c]);
        }
      }
      if (next_b < blocks) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          cur_q[r] = nxt_q[r];
          cur_s[r] = nxt_s[r];
        }
      }
    } else {
      float dot[kRows][kColumns];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
          dot[r][c] = 0.0f;
        }
      }
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        if constexpr (kColumns <= 4) {
          float4 xq[kColumns];
#pragma unroll
          for (int c = 0; c < kColumns; ++c) {
            const float4* xv = reinterpret_cast<const float4*>(
                x + (static_cast<std::int64_t>(c) * x_stride) + (b * 32));
            xq[c] = xv[q];
          }
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            const std::uint32_t word = cur_q[r].w[q];
            const float2 lo = E4m3x2(static_cast<std::uint16_t>(word & 0xffffu));
            const float2 hi = E4m3x2(static_cast<std::uint16_t>(word >> 16));
#pragma unroll
            for (int c = 0; c < kColumns; ++c) {
              dot[r][c] = fmaf(lo.x, xq[c].x, dot[r][c]);
              dot[r][c] = fmaf(lo.y, xq[c].y, dot[r][c]);
              dot[r][c] = fmaf(hi.x, xq[c].z, dot[r][c]);
              dot[r][c] = fmaf(hi.y, xq[c].w, dot[r][c]);
            }
          }
        } else {
#pragma unroll
          for (int c0 = 0; c0 < kColumns; c0 += 4) {
            constexpr int kStep = 4;
            float4 xq[kStep];
#pragma unroll
            for (int dc = 0; dc < kStep; ++dc) {
              if (c0 + dc < kColumns) {
                const float4* xv = reinterpret_cast<const float4*>(
                    x + (static_cast<std::int64_t>(c0 + dc) * x_stride) + (b * 32));
                xq[dc] = xv[q];
              }
            }
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              const std::uint32_t word = cur_q[r].w[q];
              const float2 lo = E4m3x2(static_cast<std::uint16_t>(word & 0xffffu));
              const float2 hi = E4m3x2(static_cast<std::uint16_t>(word >> 16));
#pragma unroll
              for (int dc = 0; dc < kStep; ++dc) {
                if (c0 + dc < kColumns) {
                  dot[r][c0 + dc] = fmaf(lo.x, xq[dc].x, dot[r][c0 + dc]);
                  dot[r][c0 + dc] = fmaf(lo.y, xq[dc].y, dot[r][c0 + dc]);
                  dot[r][c0 + dc] = fmaf(hi.x, xq[dc].z, dot[r][c0 + dc]);
                  dot[r][c0 + dc] = fmaf(hi.y, xq[dc].w, dot[r][c0 + dc]);
                }
              }
            }
          }
        }
      }
      float scale[kRows];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        scale[r] = E8m0(cur_s[r]);
      }
      if (next_b < blocks) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const int row = row0 + min(r, rows - 1);
          const std::uint8_t* w = codes + (static_cast<std::int64_t>(row) * k);
          cur_q[r] = LoadMxfp8Block32(w + (static_cast<std::int64_t>(next_b) * 32), aligned32);
          cur_s[r] = scales[Mxfp8ScaleOffset(row, next_b, blocks, atoms)];
        }
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
          sum[r][c] = fmaf(dot[r][c], scale[r], sum[r][c]);
        }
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

template <int kColumns, int kRows, int kWarps>
__global__ void __launch_bounds__(kWarps * 32, (kWarps == 4 && kColumns <= 4 ? 4 : 1))
    Mxfp8Gemv(const std::uint8_t* codes, const std::uint8_t* scales, const float* x, float* y,
              int n, int k, int x_stride, bool atoms) {
  const int row0 =
      ((static_cast<int>(blockIdx.x) * kWarps) + (static_cast<int>(threadIdx.x) / 32)) * kRows;
  Mxfp8GemvBody<kColumns, kRows, kWarps>(codes, scales, x, y, n, k, x_stride, atoms, row0);
}

struct Mxfp8SiblingDesc {
  const std::uint8_t* codes;
  const std::uint8_t* scales;
  float* dst;
  int n;
  int block_start;
  int atoms;
};

struct Mxfp8SiblingsKernelParams {
  Mxfp8SiblingDesc items[kMxfp8SiblingsMax];
  int count;
};

template <int kColumns, int kRows, int kWarps>
__global__ void __launch_bounds__(kWarps * 32, (kWarps == 4 && kColumns <= 4 && kRows <= 2
                                                    ? 4
                                                    : (kWarps == 4 && kColumns <= 2 ? 3 : 2)))
    Mxfp8GemvSiblings(__grid_constant__ const Mxfp8SiblingsKernelParams params, const float* x,
                      int k, int x_stride) {
  const int bid = static_cast<int>(blockIdx.x);
  int sib = 0;
#pragma unroll
  for (int i = 1; i < kMxfp8SiblingsMax; ++i) {
    if (i < params.count && bid >= params.items[i].block_start) sib = i;
  }
  const Mxfp8SiblingDesc& d = params.items[sib];
  const int local_bid = bid - d.block_start;
  const int row0 = ((local_bid * kWarps) + (static_cast<int>(threadIdx.x) / 32)) * kRows;
  Mxfp8GemvBody<kColumns, kRows, kWarps>(d.codes, d.scales, x, d.dst, d.n, k, x_stride,
                                         d.atoms != 0, row0);
}

// Mxfp8Gemv's wide form, for a wave's shared products of 9 to kColumns
// columns (`columns` at run time): each output's arithmetic is Mxfp8Gemv's
// (lane l takes the row's 32-code blocks l, l + 32, ..., the same 32-term
// dot product, scale and warp sum). The block stages x in shared memory a
// half-block (16 values per lane, 512 values per column) at a time so shared
// memory stays at 40 KiB; each lane's 16 values are padded to 20 floats so
// its four 16-byte reads do not conflict. Columns past `columns` repeat the
// last column and are not written.
constexpr int kWideLaneStride = 20;  // floats a lane's 16 values take

template <int kColumns, int kRows, int kWarps>
__device__ __forceinline__ void Mxfp8GemvWideBody(const std::uint8_t* __restrict__ codes,
                                                  const std::uint8_t* __restrict__ scales,
                                                  const float* x, float* y, int n, int k,
                                                  int x_stride, int columns, bool atoms, int row0) {
  __shared__ __align__(16) float xs[kColumns][32 * kWideLaneStride];
  const int lane = static_cast<int>(threadIdx.x) % 32;
  // A warp past the last row still stages x with the block.
  const bool active = row0 < n;
  const int rows = active ? min(kRows, n - row0) : 1;
  const int first = active ? row0 : 0;
  const int blocks = k / 32;
  const bool aligned32 = (reinterpret_cast<std::uintptr_t>(codes) & 31U) == 0U;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const std::uint8_t* w = codes + (static_cast<std::int64_t>(first + min(r, rows - 1)) * k);
    for (int b = lane; active && b < min(blocks, 32); b += 32) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w + (static_cast<std::int64_t>(b) * 32)));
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
  for (int base = 0; base < blocks; base += 32) {
    const int b = base + lane;
    Mxfp8Block32 blk[kRows];
    std::uint8_t sb[kRows];
    if (active && b < blocks) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const int row = row0 + min(r, rows - 1);
        blk[r] = LoadMxfp8Block32(
            codes + (static_cast<std::int64_t>(row) * k) + (static_cast<std::int64_t>(b) * 32),
            aligned32);
        sb[r] = __ldg(scales + Mxfp8ScaleOffset(row, b, blocks, atoms));
      }
    }
    float dot[kRows][kColumns];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        dot[r][c] = 0.0f;
      }
    }
    const int chunk_blocks = min(32, blocks - base);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      // Stage half-block `half` (16 floats per block) for every column.
      if (chunk_blocks == 32) {
        constexpr int kStageTotal = kColumns * 128;
#pragma unroll 1
        for (int i = static_cast<int>(threadIdx.x); i < kStageTotal; i += kWarps * 32) {
          const int c = i >> 7;
          const int j = i & 127;
          const int blk_idx = j >> 2;
          const int q4 = j & 3;
          const int col = min(c, columns - 1);
          const float4 a = *reinterpret_cast<const float4*>(
              x + (static_cast<std::int64_t>(col) * x_stride) +
              (static_cast<std::int64_t>(base + blk_idx) * 32) + (half * 16) + (q4 * 4));
          *reinterpret_cast<float4*>(&xs[c][(blk_idx * kWideLaneStride) + (q4 * 4)]) = a;
        }
      } else {
        for (int i = static_cast<int>(threadIdx.x); i < kColumns * chunk_blocks * 4;
             i += kWarps * 32) {
          const int c = i / (chunk_blocks * 4);
          const int j = i % (chunk_blocks * 4);
          const int blk_idx = j / 4;
          const int q4 = j % 4;
          const int col = min(c, columns - 1);
          const float4 a = *reinterpret_cast<const float4*>(
              x + (static_cast<std::int64_t>(col) * x_stride) +
              (static_cast<std::int64_t>(base + blk_idx) * 32) + (half * 16) + (q4 * 4));
          *reinterpret_cast<float4*>(&xs[c][(blk_idx * kWideLaneStride) + (q4 * 4)]) = a;
        }
      }
      __syncthreads();
      if (active && b < blocks) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          float wf[16];
          const uint4 hw = make_uint4(blk[r].w[half * 4 + 0], blk[r].w[half * 4 + 1],
                                      blk[r].w[half * 4 + 2], blk[r].w[half * 4 + 3]);
          Decode16(hw, wf);
#pragma unroll
          for (int c = 0; c < kColumns; ++c) {
            const float4* xv = reinterpret_cast<const float4*>(&xs[c][lane * kWideLaneStride]);
            float d = dot[r][c];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float4 a = xv[i];
              d = fmaf(wf[4 * i + 0], a.x, d);
              d = fmaf(wf[4 * i + 1], a.y, d);
              d = fmaf(wf[4 * i + 2], a.z, d);
              d = fmaf(wf[4 * i + 3], a.w, d);
            }
            dot[r][c] = d;
          }
        }
      }
      __syncthreads();
    }
    if (active && b < blocks) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const float scale = E8m0(sb[r]);
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
          sum[r][c] = fmaf(dot[r][c], scale, sum[r][c]);
        }
      }
    }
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

template <int kColumns, int kRows, int kWarps>
__global__ void __launch_bounds__(kWarps * 32, kWarps == 8 ? 2 : 1)
    Mxfp8GemvWide(const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
                  const float* x, float* y, int n, int k, int x_stride, int columns, bool atoms) {
  const int row0 =
      ((static_cast<int>(blockIdx.x) * kWarps) + (static_cast<int>(threadIdx.x) / 32)) * kRows;
  Mxfp8GemvWideBody<kColumns, kRows, kWarps>(codes, scales, x, y, n, k, x_stride, columns, atoms,
                                             row0);
}

// The wide form for small outputs (beta/alpha, the shared expert, the
// indexer, the router-sized products): no staging, x read through L1, each
// warp several rows. Each output's arithmetic is Mxfp8Gemv's.
template <int kColumns, int kRows, int kWarps>
__device__ __forceinline__ void Mxfp8GemvWideRowsBody(const std::uint8_t* __restrict__ codes,
                                                      const std::uint8_t* __restrict__ scales,
                                                      const float* x, float* y, int n, int k,
                                                      int x_stride, int columns, bool atoms,
                                                      int row0) {
  const int lane = static_cast<int>(threadIdx.x) % 32;
  if (row0 >= n) {
    return;
  }
  const int rows = min(kRows, n - row0);
  const int blocks = k / 32;
  const bool aligned32 = (reinterpret_cast<std::uintptr_t>(codes) & 31U) == 0U;
  ggml_cuda_pdl_sync();
  float sum[kRows][kColumns];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      sum[r][c] = 0.0f;
    }
  }
  for (int b = lane; b < blocks; b += 32) {
    Mxfp8Block32 blk[kRows];
    float scale[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const int row = row0 + min(r, rows - 1);
      blk[r] = LoadMxfp8Block32(
          codes + (static_cast<std::int64_t>(row) * k) + (static_cast<std::int64_t>(b) * 32),
          aligned32);
      scale[r] = E8m0(__ldg(scales + Mxfp8ScaleOffset(row, b, blocks, atoms)));
    }
#pragma unroll 1
    for (int c = 0; c < kColumns; ++c) {
      const int col = min(c, columns - 1);
      const float4* xv = reinterpret_cast<const float4*>(
          x + (static_cast<std::int64_t>(col) * x_stride) + (b * 32));
      float dot[kRows];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        dot[r] = 0.0f;
      }
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float4 a = xv[q];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const std::uint32_t word = blk[r].w[q];
          const float2 lo = E4m3x2(static_cast<std::uint16_t>(word & 0xffffu));
          const float2 hi = E4m3x2(static_cast<std::uint16_t>(word >> 16));
          dot[r] = fmaf(lo.x, a.x, dot[r]);
          dot[r] = fmaf(lo.y, a.y, dot[r]);
          dot[r] = fmaf(hi.x, a.z, dot[r]);
          dot[r] = fmaf(hi.y, a.w, dot[r]);
        }
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        sum[r][c] = fmaf(dot[r], scale[r], sum[r][c]);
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

template <int kColumns, int kRows, int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    Mxfp8GemvWideRows(const std::uint8_t* __restrict__ codes,
                      const std::uint8_t* __restrict__ scales, const float* x, float* y, int n,
                      int k, int x_stride, int columns, bool atoms) {
  const int row0 =
      ((static_cast<int>(blockIdx.x) * kWarps) + (static_cast<int>(threadIdx.x) / 32)) * kRows;
  Mxfp8GemvWideRowsBody<kColumns, kRows, kWarps>(codes, scales, x, y, n, k, x_stride, columns,
                                                 atoms, row0);
}

template <int kColumns, int kRows, int kWarps>
__global__ void __launch_bounds__(kWarps * 32, (kWarps == 8 && kColumns <= 14) ? 2 : 1)
    Mxfp8GemvSiblingsWide(__grid_constant__ const Mxfp8SiblingsKernelParams params, const float* x,
                          int k, int x_stride, int columns) {
  const int bid = static_cast<int>(blockIdx.x);
  int sib = 0;
#pragma unroll
  for (int i = 1; i < kMxfp8SiblingsMax; ++i) {
    if (i < params.count && bid >= params.items[i].block_start) sib = i;
  }
  const Mxfp8SiblingDesc& d = params.items[sib];
  const int local_bid = bid - d.block_start;
  const int row0 = ((local_bid * kWarps) + (static_cast<int>(threadIdx.x) / 32)) * kRows;
  Mxfp8GemvWideBody<kColumns, kRows, kWarps>(d.codes, d.scales, x, d.dst, d.n, k, x_stride, columns,
                                             d.atoms != 0, row0);
}

// One block per id, striding across the row when values exceed blockDim.x.
__global__ void Nvfp4RowsKernel(const std::uint8_t* __restrict__ table, std::int64_t rows,
                                const std::int32_t* __restrict__ ids,
                                const float* __restrict__ global, float* __restrict__ out,
                                int values) {
  const std::int64_t i = blockIdx.x;
  const std::int32_t id = ids[i];
  float* dst_row = out + i * values;
  if (id < 0 || id >= rows) {
    const float nan_val = __uint_as_float(0x7fc00000u);
    for (int j = static_cast<int>(threadIdx.x); j < values; j += static_cast<int>(blockDim.x)) {
      dst_row[j] = nan_val;
    }
    return;
  }
  const int row_bytes = values / 2 + values / 16;
  const std::uint8_t* row = table + static_cast<std::int64_t>(id) * row_bytes;
  const float gscale = global[0];
  for (int j = static_cast<int>(threadIdx.x); j < values; j += static_cast<int>(blockDim.x)) {
    const std::uint8_t byte = row[j / 2];
    const std::uint8_t code = (j % 2 == 0) ? (byte & 0x0f) : (byte >> 4);
    const std::uint8_t scale_code = row[values / 2 + j / 16];
    const float scale = precision::Ue4m3(scale_code);
    dst_row[j] = precision::E2m1(code) * scale * gscale;
  }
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

// One block a row, 1,024 threads reading aligned rows four floats a load with
// kArgmaxFastUnroll loads in flight, then warp-shuffle reduction. Better is
// commutative and associative over non-NaN candidates, so the order of scans
// never changes the argmax. With kProbability, a single-pass online softmax
// (max, sum exp(v - max)) runs in the same pass with zero extra DRAM read and
// writes top1_prob = 1 / sum (packed as float bits in I32) after the indices.
constexpr int kArgmaxFastThreads = 1024;
constexpr int kArgmaxFastUnroll = 4;

__device__ __forceinline__ Best WarpBest(Best b) {
  for (int o = 16; o > 0; o >>= 1) {
    const Best other{__shfl_xor_sync(0xffffffffU, b.value, o),
                     __shfl_xor_sync(0xffffffffU, b.index, o)};
    b = Better(b, other);
  }
  return b;
}

struct BestProb {
  Best best;
  float sum;
};

__device__ __forceinline__ BestProb CombineBestProb(BestProb a, BestProb b) {
  if (a.best.index < 0) return b;
  if (b.best.index < 0) return a;
  const Best merged = Better(a.best, b.best);
  const float m = merged.value;
  const float sa = (a.best.value == m) ? a.sum : (a.sum * expf(a.best.value - m));
  const float sb = (b.best.value == m) ? b.sum : (b.sum * expf(b.best.value - m));
  return BestProb{merged, sa + sb};
}

__device__ __forceinline__ BestProb WarpBestProb(BestProb bp) {
  for (int o = 16; o > 0; o >>= 1) {
    const BestProb other{Best{__shfl_xor_sync(0xffffffffU, bp.best.value, o),
                              __shfl_xor_sync(0xffffffffU, bp.best.index, o)},
                         __shfl_xor_sync(0xffffffffU, bp.sum, o)};
    bp = CombineBestProb(bp, other);
  }
  return bp;
}

template <bool kHostGreedy, bool kProbability = false>
__global__ void __launch_bounds__(kArgmaxFastThreads)
    ArgmaxFastKernel(const float* __restrict__ x, std::int32_t* __restrict__ out, int n,
                     std::int64_t row_stride) {
  const float* row = x + static_cast<std::int64_t>(blockIdx.x) * row_stride;
  const int tid = static_cast<int>(threadIdx.x);
  Best best{0.0f, -1};
  float sum = 0.0f;
  const auto take = [&](float v, int i) {
    if (isnan(v)) return;
    if constexpr (kProbability) {
      if (best.index < 0) {
        best = Best{v, i};
        sum = 1.0f;
      } else if (v > best.value) {
        sum = (sum * expf(best.value - v)) + 1.0f;
        best = Best{v, i};
      } else if (v == best.value) {
        sum += 1.0f;
        if (i < best.index) best.index = i;
      } else {
        sum += expf(v - best.value);
      }
    } else {
      best = Better(best, Best{v, i});
    }
  };
  // The aligned head of the row four at a time (block-uniform: the row's
  // address decides), the rest one at a time.
  int scalar_from = 0;
  if ((reinterpret_cast<std::uintptr_t>(row) & 15U) == 0) {
    const int quads = n / 4;
    const auto* q = reinterpret_cast<const float4*>(row);
    constexpr int kStep = kArgmaxFastThreads * kArgmaxFastUnroll;
    int base = 0;
    for (; base + kStep <= quads; base += kStep) {
      float4 f[kArgmaxFastUnroll];
#pragma unroll
      for (int u = 0; u < kArgmaxFastUnroll; ++u) f[u] = q[base + (u * kArgmaxFastThreads) + tid];
#pragma unroll
      for (int u = 0; u < kArgmaxFastUnroll; ++u) {
        const int i = 4 * (base + (u * kArgmaxFastThreads) + tid);
        take(f[u].x, i);
        take(f[u].y, i + 1);
        take(f[u].z, i + 2);
        take(f[u].w, i + 3);
      }
    }
    for (int j = base + tid; j < quads; j += kArgmaxFastThreads) {
      const float4 f = q[j];
      take(f.x, 4 * j);
      take(f.y, (4 * j) + 1);
      take(f.z, (4 * j) + 2);
      take(f.w, (4 * j) + 3);
    }
    scalar_from = 4 * quads;
  }
  for (int i = scalar_from + tid; i < n; i += kArgmaxFastThreads) take(row[i], i);
  __shared__ float values[kArgmaxFastThreads / 32];
  __shared__ int indices[kArgmaxFastThreads / 32];
  __shared__ float sums[kArgmaxFastThreads / 32];
  if constexpr (kProbability) {
    BestProb bp = WarpBestProb(BestProb{best, sum});
    if ((tid & 31) == 0) {
      values[tid >> 5] = bp.best.value;
      indices[tid >> 5] = bp.best.index;
      sums[tid >> 5] = bp.sum;
    }
    __syncthreads();
    if (tid < 32) {
      bp = WarpBestProb(BestProb{Best{values[tid], indices[tid]}, sums[tid]});
      if (tid == 0) {
        const bool host_nan = kHostGreedy && isnan(row[0]);
        out[blockIdx.x] = (host_nan || bp.best.index < 0) ? 0 : bp.best.index;
        const float p = (host_nan || bp.best.index < 0 || !(bp.sum > 0.0f) || !isfinite(bp.sum))
                            ? 0.0f
                            : (1.0f / bp.sum);
        out[gridDim.x + blockIdx.x] = __float_as_int(p);
      }
    }
  } else {
    best = WarpBest(best);
    if ((tid & 31) == 0) {
      values[tid >> 5] = best.value;
      indices[tid >> 5] = best.index;
    }
    __syncthreads();
    if (tid < 32) {
      best = WarpBest(Best{values[tid], indices[tid]});
      if (tid == 0) {
        // A row of NaN gives 0, never -1: the index feeds unchecked row
        // lookups (the Markov head's, the verify's embedding rows).
        out[blockIdx.x] = (kHostGreedy && isnan(row[0])) || best.index < 0 ? 0 : best.index;
      }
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

__device__ __forceinline__ float ClampedRelu2QuantElem(float x, float clamp_scale) {
  if (!(x > 0.0f)) return 0.0f;
  if (clamp_scale > 0.0f) {
    x = __bfloat162float(__float2bfloat16_rn(clamp_scale * tanhf(x / clamp_scale)));
  }
  return x * x;
}

// Warp-coalesced 8-lane subwarp MXFP8 quantizer (4 elements = 1 float4 per
// thread, 8 consecutive lanes per 32-value block, 32 blocks per 256-thread CTA):
// replaces 128-byte strided loads and 32-byte strided stores with 100%
// contiguous warp transactions while remaining bit-identical to Mxfp8QuantizeKernel.
template <bool kApplyRelu2>
__global__ void Mxfp8QuantizeSubwarp8F32Kernel(const float* __restrict__ x, std::int64_t x_stride,
                                               std::uint8_t* __restrict__ codes,
                                               std::uint8_t* __restrict__ scales, int k, int rows,
                                               std::int64_t items, float clamp_scale) {
  const std::int64_t tid_global =
      (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const std::int64_t blk_idx = tid_global >> 3;
  const int sub_lane = static_cast<int>(threadIdx.x) & 7;
  if (blk_idx >= items) return;

  const int blocks = k / 32;
  const int r = static_cast<int>(blk_idx / blocks);
  const int b = static_cast<int>(blk_idx % blocks);
  const std::uint64_t at =
      moe::SfOffset(static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(b),
                    static_cast<std::uint64_t>(blocks));
  if (r >= rows) {
    if (sub_lane == 0) scales[at] = 0;
    return;
  }

  const auto* row_f4 =
      reinterpret_cast<const float4*>(x + (static_cast<std::int64_t>(r) * x_stride) + (b * 32));
  float4 v4 = row_f4[sub_lane];
  if constexpr (kApplyRelu2) {
    v4.x = ClampedRelu2QuantElem(v4.x, clamp_scale);
    v4.y = ClampedRelu2QuantElem(v4.y, clamp_scale);
    v4.z = ClampedRelu2QuantElem(v4.z, clamp_scale);
    v4.w = ClampedRelu2QuantElem(v4.w, clamp_scale);
  }
  const unsigned sub_mask = 0xffU << (threadIdx.x & 24U);
  float amax = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
  amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));

  const std::uint32_t e = mxfp8::ScaleCode(amax);
  const float inverse = mxfp8::InverseScale(e);
  const std::uint32_t packed = mxfp8::Pack4(v4.x, v4.y, v4.z, v4.w, inverse);
  auto* out_u32 =
      reinterpret_cast<std::uint32_t*>(codes + (static_cast<std::int64_t>(r) * k) + (b * 32));
  out_u32[sub_lane] = packed;
  if (sub_lane == 0) {
    scales[at] = static_cast<std::uint8_t>(e);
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

// 9 to 16 columns: a wave's shared products. Measured on GB10 (M=12/16):
// SMEM-staged Mxfp8GemvWide avoids Mxfp8GemvWideRows's local-memory spills and
// 12-16x redundant E4M3 decodes while preserving exact deterministic reduction
// order (2.1-2.9x faster on n=640 shared expert, 1.44x faster on n=48 GDN
// alpha/beta, +7% on n=2560 k=6144 GDN o_proj).
template <int kColumns>
void LaunchGemvWideColumns(const ggml_tensor* node, cudaStream_t stream) {
  const auto n = node->src[0]->ne[1];
  if (n >= 256) {
    LaunchGemvWideKernel<kColumns, 2, 8>(Mxfp8GemvWide<kColumns, 2, 8>, node, stream);
  } else {
    LaunchGemvWideKernel<kColumns, 1, 8>(Mxfp8GemvWide<kColumns, 1, 8>, node, stream);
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
  LaunchGemvSchedule<kColumns, kRows, 4>(node, stream);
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
        if (node->src[2]->ne[1] <= 10) {
          LaunchGemvWideColumns<10>(node, stream);
        } else if (node->src[2]->ne[1] <= 12) {
          LaunchGemvWideColumns<12>(node, stream);
        } else if (node->src[2]->ne[1] <= 14) {
          LaunchGemvWideColumns<14>(node, stream);
        } else {
          LaunchGemvWideColumns<16>(node, stream);
        }
        break;
    }
  });
}

namespace {

template <int kColumns, int kRows, int kWarps>
void LaunchMxfp8SiblingsSchedule(const ggml_tensor* node, cudaStream_t stream) {
  const int count = static_cast<int>(LlmpOpInt(node, 0));
  const auto atoms_mask = static_cast<std::uint32_t>(LlmpOpInt(node, 1));
  const ggml_tensor* x = node->src[2 * count];
  const int k = static_cast<int>(x->ne[0]);
  const int x_stride = static_cast<int>(x->nb[1] / sizeof(float));
  const int per_block = kWarps * kRows;
  Mxfp8SiblingsLayout layout{};
  layout.rows = x->ne[1];
  layout.count = count;
  Mxfp8SiblingsKernelParams params{};
  params.count = count;
  auto* base = static_cast<std::uint8_t*>(node->data);
  int block_cursor = 0;
  for (int i = 0; i < count; ++i) {
    const ggml_tensor* codes = node->src[i];
    const ggml_tensor* scales = node->src[count + i];
    const int n = static_cast<int>(codes->ne[1]);
    layout.n[static_cast<std::size_t>(i)] = n;
    params.items[i] = Mxfp8SiblingDesc{
        .codes = static_cast<const std::uint8_t*>(codes->data),
        .scales = static_cast<const std::uint8_t*>(scales->data),
        .dst = reinterpret_cast<float*>(base + layout.offset(i)),
        .n = n,
        .block_start = block_cursor,
        .atoms = (((atoms_mask >> i) & 1U) != 0U) ? 1 : 0,
    };
    block_cursor += (n + per_block - 1) / per_block;
  }
  const dim3 grid(static_cast<unsigned>(block_cursor));
  ggml_cuda_kernel_launch(Mxfp8GemvSiblings<kColumns, kRows, kWarps>,
                          ggml_cuda_kernel_launch_params(grid, dim3(kWarps * 32), 0, stream),
                          params, static_cast<const float*>(x->data), k, x_stride);
}

template <int kColumns>
void LaunchMxfp8SiblingsForCols(const ggml_tensor* node, cudaStream_t stream, std::uint64_t total_n,
                                std::uint64_t sms) {
  if constexpr (kColumns == 1) {
    LaunchMxfp8SiblingsSchedule<kColumns, 1, 4>(node, stream);
  } else if constexpr (kColumns <= 4) {
    if (sms > 0 && total_n <= sms * 4U) {
      LaunchMxfp8SiblingsSchedule<kColumns, 1, 4>(node, stream);
    } else if (sms > 0 && total_n <= sms * 16U) {
      LaunchMxfp8SiblingsSchedule<kColumns, 2, 4>(node, stream);
    } else {
      LaunchMxfp8SiblingsSchedule<kColumns, 4, 4>(node, stream);
    }
  } else {
    LaunchMxfp8SiblingsSchedule<kColumns, 2, 4>(node, stream);
  }
}

template <int kColumns, int kRows, int kWarps>
void LaunchMxfp8SiblingsWideSchedule(const ggml_tensor* node, cudaStream_t stream) {
  const int count = static_cast<int>(LlmpOpInt(node, 0));
  const auto atoms_mask = static_cast<std::uint32_t>(LlmpOpInt(node, 1));
  const ggml_tensor* x = node->src[2 * count];
  const int k = static_cast<int>(x->ne[0]);
  const int columns = static_cast<int>(x->ne[1]);
  const int x_stride = static_cast<int>(x->nb[1] / sizeof(float));
  const int per_block = kWarps * kRows;
  Mxfp8SiblingsLayout layout{};
  layout.rows = x->ne[1];
  layout.count = count;
  Mxfp8SiblingsKernelParams params{};
  params.count = count;
  auto* base = static_cast<std::uint8_t*>(node->data);
  int block_cursor = 0;
  for (int i = 0; i < count; ++i) {
    const ggml_tensor* codes = node->src[i];
    const ggml_tensor* scales = node->src[count + i];
    const int n = static_cast<int>(codes->ne[1]);
    layout.n[static_cast<std::size_t>(i)] = n;
    params.items[i] = Mxfp8SiblingDesc{
        .codes = static_cast<const std::uint8_t*>(codes->data),
        .scales = static_cast<const std::uint8_t*>(scales->data),
        .dst = reinterpret_cast<float*>(base + layout.offset(i)),
        .n = n,
        .block_start = block_cursor,
        .atoms = (((atoms_mask >> i) & 1U) != 0U) ? 1 : 0,
    };
    block_cursor += (n + per_block - 1) / per_block;
  }
  const dim3 grid(static_cast<unsigned>(block_cursor));
  ggml_cuda_kernel_launch(Mxfp8GemvSiblingsWide<kColumns, kRows, kWarps>,
                          ggml_cuda_kernel_launch_params(grid, dim3(kWarps * 32), 0, stream),
                          params, static_cast<const float*>(x->data), k, x_stride, columns);
}

}  // namespace

std::expected<void, KernelFailure> RunMxfp8Siblings(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMxfp8Siblings(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const int count = static_cast<int>(LlmpOpInt(node, 0));
    const ggml_tensor* x = node->src[2 * count];
    std::uint64_t total_n = 0;
    for (int i = 0; i < count; ++i) {
      total_n += static_cast<std::uint64_t>(node->src[i]->ne[1]);
    }
    const auto sms = static_cast<std::uint64_t>(ggml_cuda_info().devices[context.device].nsm);
    cudaStream_t stream = context.stream();
    switch (x->ne[1]) {
      case 1:
        LaunchMxfp8SiblingsForCols<1>(node, stream, total_n, sms);
        break;
      case 2:
        LaunchMxfp8SiblingsForCols<2>(node, stream, total_n, sms);
        break;
      case 3:
        LaunchMxfp8SiblingsForCols<3>(node, stream, total_n, sms);
        break;
      case 4:
        LaunchMxfp8SiblingsForCols<4>(node, stream, total_n, sms);
        break;
      case 5:
        LaunchMxfp8SiblingsForCols<5>(node, stream, total_n, sms);
        break;
      case 6:
        LaunchMxfp8SiblingsForCols<6>(node, stream, total_n, sms);
        break;
      case 7:
        LaunchMxfp8SiblingsForCols<7>(node, stream, total_n, sms);
        break;
      case 8:
        LaunchMxfp8SiblingsForCols<8>(node, stream, total_n, sms);
        break;
      default:
        if (x->ne[1] <= 10) {
          if (total_n >= 256) {
            LaunchMxfp8SiblingsWideSchedule<10, 2, 8>(node, stream);
          } else {
            LaunchMxfp8SiblingsWideSchedule<10, 1, 8>(node, stream);
          }
        } else if (x->ne[1] <= 12) {
          if (total_n >= 256) {
            LaunchMxfp8SiblingsWideSchedule<12, 2, 8>(node, stream);
          } else {
            LaunchMxfp8SiblingsWideSchedule<12, 1, 8>(node, stream);
          }
        } else if (x->ne[1] <= 14) {
          if (total_n >= 256) {
            LaunchMxfp8SiblingsWideSchedule<14, 2, 8>(node, stream);
          } else {
            LaunchMxfp8SiblingsWideSchedule<14, 1, 8>(node, stream);
          }
        } else {
          if (total_n >= 256) {
            LaunchMxfp8SiblingsWideSchedule<16, 2, 8>(node, stream);
          } else {
            LaunchMxfp8SiblingsWideSchedule<16, 1, 8>(node, stream);
          }
        }
        break;
    }
  });
}

std::expected<void, KernelFailure> RunSampleRows(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSampleRows(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const auto stride = static_cast<std::int64_t>(x->nb[1] / sizeof(float));
    const auto* logits = static_cast<const float*>(x->data);
    const auto n = static_cast<int>(x->ne[0]);
    const auto* rows = static_cast<const std::int32_t*>(node->src[1]->data);
    auto* records = static_cast<std::int32_t*>(node->data);
    const auto count = static_cast<unsigned>(x->ne[1]);
    CUDA_CHECK(::llmp::kernels::device::LaunchSampleRows(context.stream(), count, logits, n, stride,
                                                         rows, records));
  });
}

std::expected<void, KernelFailure> RunArgmax(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckArgmax(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const auto stride = static_cast<std::int64_t>(x->nb[1] / sizeof(float));
    const bool probability = LlmpOpInt(node, 0) == 1;
    const bool host_greedy =
        LlmpOpInt(node, 1) == static_cast<std::int32_t>(ArgmaxFlavor::kHostGreedy);
    if (probability && host_greedy) {
      ArgmaxFastKernel<true, true>
          <<<static_cast<unsigned>(x->ne[1]), kArgmaxFastThreads, 0, context.stream()>>>(
              static_cast<const float*>(x->data), static_cast<std::int32_t*>(node->data),
              static_cast<int>(x->ne[0]), stride);
    } else if (probability) {
      ArgmaxFastKernel<false, true>
          <<<static_cast<unsigned>(x->ne[1]), kArgmaxFastThreads, 0, context.stream()>>>(
              static_cast<const float*>(x->data), static_cast<std::int32_t*>(node->data),
              static_cast<int>(x->ne[0]), stride);
    } else if (host_greedy) {
      ArgmaxFastKernel<true, false>
          <<<static_cast<unsigned>(x->ne[1]), kArgmaxFastThreads, 0, context.stream()>>>(
              static_cast<const float*>(x->data), static_cast<std::int32_t*>(node->data),
              static_cast<int>(x->ne[0]), stride);
    } else {
      ArgmaxFastKernel<false, false>
          <<<static_cast<unsigned>(x->ne[1]), kArgmaxFastThreads, 0, context.stream()>>>(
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
    const unsigned threads = static_cast<unsigned>(values < 1024 ? values : 1024);
    Nvfp4RowsKernel<<<ids, threads, 0, context.stream()>>>(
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
    const auto stride = static_cast<std::int64_t>(x->nb[1] / ggml_type_size(x->type));
    if (x->type == GGML_TYPE_BF16) {
      const auto grid = static_cast<unsigned>((items + kThreads - 1) / kThreads);
      Mxfp8QuantizeKernel<<<grid, kThreads, 0, context.stream()>>>(
          static_cast<const __nv_bfloat16*>(x->data), stride, base + layout.codes(),
          base + layout.scales(), k, rows, items);
    } else if ((stride % 4) == 0 && (reinterpret_cast<std::uintptr_t>(x->data) % 16U) == 0U &&
               items <= (INT64_MAX / 8)) {
      constexpr int kBlocksPerCta = kThreads / 8;
      const auto grid = static_cast<unsigned>((items + kBlocksPerCta - 1) / kBlocksPerCta);
      Mxfp8QuantizeSubwarp8F32Kernel<false><<<grid, kThreads, 0, context.stream()>>>(
          static_cast<const float*>(x->data), stride, base + layout.codes(), base + layout.scales(),
          k, rows, items, 0.0f);
    } else {
      const auto grid = static_cast<unsigned>((items + kThreads - 1) / kThreads);
      Mxfp8QuantizeKernel<<<grid, kThreads, 0, context.stream()>>>(
          static_cast<const float*>(x->data), stride, base + layout.codes(), base + layout.scales(),
          k, rows, items);
    }
  });
}

std::expected<void, KernelFailure> RunRelu2Mxfp8Quantize(LaunchContext& launch, ggml_tensor* act,
                                                         ggml_tensor* quant) {
  if (auto checked = CheckRelu2Mxfp8Quantize(act, quant); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [act, quant](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = act->src[0];
    const float clamp_scale = LlmpOpOf(act) == LlmpOp::kClampedRelu2 ? LlmpOpFloat(act, 0) : 0.0f;
    const int k = LlmpOpInt(quant, 0);
    const int rows = LlmpOpInt(quant, 1);
    const mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(k),
                                   .rows = static_cast<std::uint64_t>(rows)};
    auto* base = static_cast<std::uint8_t*>(quant->data);
    const std::int64_t items = static_cast<std::int64_t>(mxfp8::PaddedRows(layout.rows)) * (k / 32);
    constexpr int kThreads = 256;
    constexpr int kBlocksPerCta = kThreads / 8;
    const auto grid = static_cast<unsigned>((items + kBlocksPerCta - 1) / kBlocksPerCta);
    const auto stride = static_cast<std::int64_t>(x->nb[1] / sizeof(float));
    Mxfp8QuantizeSubwarp8F32Kernel<true><<<grid, kThreads, 0, context.stream()>>>(
        static_cast<const float*>(x->data), stride, base + layout.codes(), base + layout.scales(),
        k, rows, items, clamp_scale);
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void Mxfp8CpAsyncCg16(void* smem_ptr, const void* gmem_ptr) {
  const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr)
               : "memory");
}

__device__ __forceinline__ void Mxfp8CpAsyncCg16Zero(void* smem_ptr, const void* gmem_ptr) {
  const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(smem_addr), "l"(gmem_ptr)
               : "memory");
}

__device__ __forceinline__ void Mxfp8CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void Mxfp8CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

__device__ __forceinline__ void MmaBf16M16N8K16(float d[4], std::uint32_t a0, std::uint32_t a1,
                                                std::uint32_t a2, std::uint32_t a3,
                                                std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

template <int kByteId>
__device__ __forceinline__ void Mxfp8MmaE4m3(float d[4], std::uint32_t a0, std::uint32_t a1,
                                             std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                             std::uint32_t b1, std::uint32_t a_scale,
                                             std::uint32_t b_scale) {
  if constexpr (kByteId == 0) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3."
        "f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(a_scale), "r"(b_scale));
  } else if constexpr (kByteId == 1) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3."
        "f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {1, 0}, %11, {1, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(a_scale), "r"(b_scale));
  } else if constexpr (kByteId == 2) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3."
        "f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {2, 0}, %11, {2, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(a_scale), "r"(b_scale));
  } else {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3."
        "f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {3, 0}, %11, {3, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(a_scale), "r"(b_scale));
  }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

// Compact 2-warp (64-thread, BN=16) or 4-warp (128-thread, BN=32/64) Blackwell
// block-scaled MXFP8 MMA kernel for small-M (m <= 16) projections where
// CUTLASS's 128x128 tile wastes 88%+ of compute or under-occupies the GPU's
// SMs. BM=16, BK=128 (4 x 32-element MXFP8 blocks), XOR-swizzled SMEM for zero
// bank conflicts, 3-stage cp.async.cg pipeline, safe PDL.
template <int kBN, int kStages, bool kBf16, bool kAdd>
__global__ void __launch_bounds__(kBN == 16 ? 64 : 128, (kBN == 64 && kStages >= 3) ? 3 : 4)
    Mxfp8CompactMmaKernel(const std::uint8_t* a, const std::uint8_t* a_scales,
                          const std::uint8_t* b, const std::uint8_t* b_scales, const float* c,
                          void* d, int m, int n, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int kWarps = (kBN == 16) ? 2 : 4;
  constexpr int kThreads = kWarps * 32;
  constexpr int kNTiles = kBN / (kWarps * 8);  // 1 for BN=16/32, 2 for BN=64
  static_assert(kBN == 16 || kBN == 32 || kBN == 64);
  static_assert(kStages >= 2 && kStages <= 3);

  alignas(16) __shared__ uint4 smem_a[kStages][16][8];
  alignas(16) __shared__ uint4 smem_b[kStages][kBN][8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int l = lane & 3;
  const int n0 = static_cast<int>(blockIdx.x) * kBN;
  if (n0 >= n) {
    return;
  }

  ggml_cuda_pdl_sync();

  const int num_k_stages = k >> 7;  // k % 128 == 0
  if (num_k_stages <= 0) {
    return;
  }
  const std::uint64_t blocks = static_cast<std::uint64_t>(k >> 5);
  constexpr int kRowsPerStep = kThreads / 8;  // 8 for 64T, 16 for 128T
  const int ar0 = tid >> 3;
  const int ac = tid & 7;

  auto issue_stage = [&](int ks, int buf) {
    const std::int64_t k_off = static_cast<std::int64_t>(ks) << 7;
#pragma unroll
    for (int i = 0; i < (16 / kRowsPerStep); ++i) {
      const int ar = (i * kRowsPerStep) + ar0;
      const int ac_swz = ac ^ (ar & 7);
      if (ar < m) {
        Mxfp8CpAsyncCg16(&smem_a[buf][ar][ac_swz],
                         a + (static_cast<std::int64_t>(ar) * k) + k_off + (ac << 4));
      } else {
        Mxfp8CpAsyncCg16Zero(&smem_a[buf][ar][ac_swz], a);
      }
    }
#pragma unroll
    for (int i = 0; i < (kBN / kRowsPerStep); ++i) {
      const int br = (i * kRowsPerStep) + ar0;
      const int bc_swz = ac ^ (br & 7);
      const int gn = n0 + br;
      if (gn < n) {
        Mxfp8CpAsyncCg16(&smem_b[buf][br][bc_swz],
                         b + (static_cast<std::int64_t>(gn) * k) + k_off + (ac << 4));
      } else {
        Mxfp8CpAsyncCg16Zero(&smem_b[buf][br][bc_swz], b);
      }
    }
    Mxfp8CpAsyncCommit();
  };

  const int preload = min(kStages - 1, num_k_stages);
  for (int s = 0; s < preload; ++s) {
    issue_stage(s, s);
  }

  float acc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    acc[nt][0] = 0.0f;
    acc[nt][1] = 0.0f;
    acc[nt][2] = 0.0f;
    acc[nt][3] = 0.0f;
  }

  const int rsc = g + ((lane & 1) * 8);
  const std::uint8_t* a_sf_ptr = a_scales + (static_cast<std::uint64_t>(rsc) * 16U);
  const std::uint8_t* b_sf_ptr[kNTiles];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int col = n0 + (((warp * kNTiles) + nt) * 8) + g;
    b_sf_ptr[nt] = b_scales + moe::SfOffset(static_cast<std::uint64_t>(col), 0U, blocks);
  }

  std::uint32_t cur_sc_a = *reinterpret_cast<const std::uint32_t*>(a_sf_ptr);
  a_sf_ptr += 512;
  std::uint32_t cur_sc_b[kNTiles];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    cur_sc_b[nt] = *reinterpret_cast<const std::uint32_t*>(b_sf_ptr[nt]);
    b_sf_ptr[nt] += 512;
  }

  for (int ks = 0; ks < num_k_stages; ++ks) {
    const int next_ks = ks + (kStages - 1);
    if (next_ks < num_k_stages) {
      issue_stage(next_ks, next_ks % kStages);
      Mxfp8CpAsyncWait<kStages - 1>();
    } else {
      Mxfp8CpAsyncWait<0>();
    }
    std::uint32_t next_sc_a = 0;
    std::uint32_t next_sc_b[kNTiles];
    if (ks + 1 < num_k_stages) {
      next_sc_a = *reinterpret_cast<const std::uint32_t*>(a_sf_ptr);
      a_sf_ptr += 512;
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        next_sc_b[nt] = *reinterpret_cast<const std::uint32_t*>(b_sf_ptr[nt]);
        b_sf_ptr[nt] += 512;
      }
    }
    __syncthreads();

    const int buf = ks % kStages;
    const std::uint32_t sc_a = cur_sc_a;
    std::uint32_t sc_b[kNTiles];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      sc_b[nt] = cur_sc_b[nt];
    }

    auto run_kb = [&](auto kb_tag) {
      constexpr int kKb = decltype(kb_tag)::value;
      const int c0 = (2 * kKb) ^ g;
      const int c1 = ((2 * kKb) + 1) ^ g;
      const std::uint32_t a0 = reinterpret_cast<const std::uint32_t*>(&smem_a[buf][g][c0])[l];
      const std::uint32_t a1 = reinterpret_cast<const std::uint32_t*>(&smem_a[buf][g + 8][c0])[l];
      const std::uint32_t a2 = reinterpret_cast<const std::uint32_t*>(&smem_a[buf][g][c1])[l];
      const std::uint32_t a3 = reinterpret_cast<const std::uint32_t*>(&smem_a[buf][g + 8][c1])[l];
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        const int br = (((warp * kNTiles) + nt) * 8) + g;
        const std::uint32_t b0 = reinterpret_cast<const std::uint32_t*>(&smem_b[buf][br][c0])[l];
        const std::uint32_t b1 = reinterpret_cast<const std::uint32_t*>(&smem_b[buf][br][c1])[l];
        Mxfp8MmaE4m3<kKb>(acc[nt], a0, a1, a2, a3, b0, b1, sc_a, sc_b[nt]);
      }
    };
    run_kb(std::integral_constant<int, 0>{});
    run_kb(std::integral_constant<int, 1>{});
    run_kb(std::integral_constant<int, 2>{});
    run_kb(std::integral_constant<int, 3>{});

    cur_sc_a = next_sc_a;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      cur_sc_b[nt] = next_sc_b[nt];
    }

    __syncthreads();
  }

  const int r0 = g;
  const int r8 = g + 8;
  if constexpr (kAdd) {
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int col = n0 + (((warp * kNTiles) + nt) * 8) + (l * 2);
      if (col < n) {
        if (r0 < m) {
          const float2 cv =
              *reinterpret_cast<const float2*>(c + (static_cast<std::int64_t>(r0) * n) + col);
          acc[nt][0] += cv.x;
          acc[nt][1] += cv.y;
        }
        if (r8 < m) {
          const float2 cv =
              *reinterpret_cast<const float2*>(c + (static_cast<std::int64_t>(r8) * n) + col);
          acc[nt][2] += cv.x;
          acc[nt][3] += cv.y;
        }
      }
    }
  }

  ggml_cuda_pdl_lc();

#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int col = n0 + (((warp * kNTiles) + nt) * 8) + (l * 2);
    if (col < n) {
      if constexpr (kBf16) {
        auto* out = static_cast<__nv_bfloat16*>(d);
        if (r0 < m) {
          *reinterpret_cast<__nv_bfloat162*>(out + (static_cast<std::int64_t>(r0) * n) + col) =
              __float22bfloat162_rn(make_float2(acc[nt][0], acc[nt][1]));
        }
        if (r8 < m) {
          *reinterpret_cast<__nv_bfloat162*>(out + (static_cast<std::int64_t>(r8) * n) + col) =
              __float22bfloat162_rn(make_float2(acc[nt][2], acc[nt][3]));
        }
      } else {
        auto* out = static_cast<float*>(d);
        if (r0 < m) {
          *reinterpret_cast<float2*>(out + (static_cast<std::int64_t>(r0) * n) + col) =
              make_float2(acc[nt][0], acc[nt][1]);
        }
        if (r8 < m) {
          *reinterpret_cast<float2*>(out + (static_cast<std::int64_t>(r8) * n) + col) =
              make_float2(acc[nt][2], acc[nt][3]);
        }
      }
    }
  }
#else
  (void)a;
  (void)a_scales;
  (void)b;
  (void)b_scales;
  (void)c;
  (void)d;
  (void)m;
  (void)n;
  (void)k;
#endif
}

bool UseCompactMxfp8Mma(const mxfp8::Gemm& gemm) {
  return gemm.m >= 1 && gemm.m <= 16 && gemm.n >= 1 && (gemm.n % 2) == 0 && gemm.k >= 128 &&
         (gemm.k % 128) == 0;
}

void LaunchMxfp8CompactMma(const mxfp8::Gemm& gemm, int sms, cudaStream_t stream) {
  const bool use_bn64 = sms > 0 && ((gemm.n + 63) / 64) >= sms;
  const bool use_bn16 = !use_bn64 && sms > 0 && ((gemm.n + 31) / 32) < sms;
  const int bn = use_bn64 ? 64 : (use_bn16 ? 16 : 32);
  const unsigned threads = use_bn16 ? 64U : 128U;
  const dim3 grid(static_cast<unsigned>((gemm.n + bn - 1) / bn));
  const ggml_cuda_kernel_launch_params params(grid, dim3(threads), 0, stream);
  const auto* a = static_cast<const std::uint8_t*>(gemm.a);
  const auto* a_scales = static_cast<const std::uint8_t*>(gemm.a_scales);
  const auto* b = static_cast<const std::uint8_t*>(gemm.b);
  const auto* b_scales = static_cast<const std::uint8_t*>(gemm.b_scales);
  const auto* c = static_cast<const float*>(gemm.c);
  if (use_bn64) {
    if (gemm.c != nullptr) {
      ggml_cuda_kernel_launch(Mxfp8CompactMmaKernel<64, 2, false, true>, params, a, a_scales, b,
                              b_scales, c, gemm.d, gemm.m, gemm.n, gemm.k);
    } else if (gemm.bf16) {
      ggml_cuda_kernel_launch(Mxfp8CompactMmaKernel<64, 2, true, false>, params, a, a_scales, b,
                              b_scales, c, gemm.d, gemm.m, gemm.n, gemm.k);
    } else {
      ggml_cuda_kernel_launch(Mxfp8CompactMmaKernel<64, 2, false, false>, params, a, a_scales, b,
                              b_scales, c, gemm.d, gemm.m, gemm.n, gemm.k);
    }
  } else if (use_bn16) {
    if (gemm.c != nullptr) {
      ggml_cuda_kernel_launch(Mxfp8CompactMmaKernel<16, 3, false, true>, params, a, a_scales, b,
                              b_scales, c, gemm.d, gemm.m, gemm.n, gemm.k);
    } else if (gemm.bf16) {
      ggml_cuda_kernel_launch(Mxfp8CompactMmaKernel<16, 3, true, false>, params, a, a_scales, b,
                              b_scales, c, gemm.d, gemm.m, gemm.n, gemm.k);
    } else {
      ggml_cuda_kernel_launch(Mxfp8CompactMmaKernel<16, 3, false, false>, params, a, a_scales, b,
                              b_scales, c, gemm.d, gemm.m, gemm.n, gemm.k);
    }
  } else {
    if (gemm.c != nullptr) {
      ggml_cuda_kernel_launch(Mxfp8CompactMmaKernel<32, 3, false, true>, params, a, a_scales, b,
                              b_scales, c, gemm.d, gemm.m, gemm.n, gemm.k);
    } else if (gemm.bf16) {
      ggml_cuda_kernel_launch(Mxfp8CompactMmaKernel<32, 3, true, false>, params, a, a_scales, b,
                              b_scales, c, gemm.d, gemm.m, gemm.n, gemm.k);
    } else {
      ggml_cuda_kernel_launch(Mxfp8CompactMmaKernel<32, 3, false, false>, params, a, a_scales, b,
                              b_scales, c, gemm.d, gemm.m, gemm.n, gemm.k);
    }
  }
}

mxfp8::Gemm Mxfp8GemmOf(const ggml_tensor* node, bool with_residual = false) {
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
          .c = with_residual ? node->src[3]->data : nullptr,
          .d = node->data,
          .bf16 = node->type == GGML_TYPE_BF16};
}

std::expected<std::uint64_t, KernelFailure> PlanMxfp8GemmImpl(const LaunchContext& launch,
                                                              const ggml_tensor* node,
                                                              bool with_residual) {
  if (auto checked = with_residual ? CheckMxfp8GemmAdd(node) : CheckMxfp8Gemm(node); !checked) {
    return std::unexpected(checked.error());
  }
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (!BlockScaledMmaRuns(static_cast<std::uint32_t>(device.cc / 10), execution::kHwFp8) ||
      !mxfp8::Available()) {
    return std::unexpected(KernelFailure{
        .error = KernelError::kRejected,
        .detail = "the MXFP8 product needs block-scaled MMA and its SASS for this device"});
  }
  const mxfp8::Gemm gemm = Mxfp8GemmOf(node, with_residual);
  if (UseCompactMxfp8Mma(gemm)) {
    return 0;
  }
  return static_cast<std::uint64_t>(mxfp8::Scratch(gemm, device.nsm, launch.device()));
}

std::expected<void, KernelFailure> RunMxfp8GemmImpl(LaunchContext& launch, ggml_tensor* node,
                                                    bool with_residual) {
  auto scratch = PlanMxfp8GemmImpl(launch, node, with_residual);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  const int sms = ggml_cuda_info().devices[launch.device()].nsm;
  const mxfp8::Gemm gemm0 = Mxfp8GemmOf(node, with_residual);
  if (UseCompactMxfp8Mma(gemm0)) {
    return launch.Run(base::Bytes(0), [gemm0, sms](ggml_backend_cuda_context& context) {
      LaunchMxfp8CompactMma(gemm0, sms, context.stream());
    });
  }
  int status = 0;
  auto ran = launch.Run(base::Bytes(*scratch), [&](ggml_backend_cuda_context& context) {
    mxfp8::Gemm gemm = gemm0;
    if (*scratch > 0) {
      ggml_cuda_pool_alloc<std::uint8_t> pool(context.pool(), *scratch);
      gemm.scratch = pool.get();
      status = mxfp8::Run(gemm, sms, context.stream(), context.device);
    } else {
      status = mxfp8::Run(gemm, sms, context.stream(), context.device);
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

}  // namespace

std::expected<std::uint64_t, KernelFailure> PlanMxfp8Gemm(const LaunchContext& launch,
                                                          const ggml_tensor* node) {
  return PlanMxfp8GemmImpl(launch, node, false);
}

std::expected<void, KernelFailure> RunMxfp8Gemm(LaunchContext& launch, ggml_tensor* node) {
  return RunMxfp8GemmImpl(launch, node, false);
}

std::expected<std::uint64_t, KernelFailure> PlanMxfp8GemmAdd(const LaunchContext& launch,
                                                             const ggml_tensor* node) {
  return PlanMxfp8GemmImpl(launch, node, true);
}

std::expected<void, KernelFailure> RunMxfp8GemmAdd(LaunchContext& launch, ggml_tensor* node) {
  return RunMxfp8GemmImpl(launch, node, true);
}

namespace {

struct CompactPanels {
  const __nv_bfloat16* weight[4]{};
  void* out[4]{};
  int width[4]{};
};

// One CTA covers all activation rows so each weight panel is streamed once.
template <int kBM, int kBN, int kStages, bool kBf16Out, bool kF32Act, int BK = 64>
__global__ void __launch_bounds__(kBN == 16 ? 64 : 128)
    Bf16CompactMmaKernel(const void* a, CompactPanels panels, int m, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kWarps = (kBN == 16) ? 2 : 4;
  constexpr int kThreads = kWarps * 32;
  constexpr int kNTiles = kBN / (kWarps * 8);
  static_assert(kBN == 16 || kBN == 32 || kBN == 64);
  static_assert(kStages >= 2 && kStages <= 3);

  constexpr int vectors = BK / 8;
  extern __shared__ uint4 storage[];
  auto smem_a = reinterpret_cast<uint4(*)[kBM][vectors]>(storage);
  auto smem_b = reinterpret_cast<uint4(*)[kBN][vectors]>(storage + kStages * kBM * vectors);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int l = lane & 3;
  unsigned tile = blockIdx.x;
  const auto* b = panels.weight[0];
  void* d = panels.out[0];
  int n = panels.width[0];
  // Use constant offsets into the launch arguments, avoiding a per-thread
  // copy of all four descriptors for dynamic indexing.
  if constexpr (BK >= 128) {
#pragma unroll
    for (int peer = 1; peer < 4; ++peer) {
      const auto tiles = static_cast<unsigned>(1 + (n - 1) / kBN);
      if (tile >= tiles) {
        tile -= tiles;
        b = panels.weight[peer];
        d = panels.out[peer];
        n = panels.width[peer];
      }
    }
  }
  const int n0 = static_cast<int>(tile) * kBN;
  if (n0 >= n) {
    return;
  }

  const int num_k_stages = k / BK;
  if (num_k_stages <= 0) {
    return;
  }

  ggml_cuda_pdl_sync();

  constexpr int kRowsPerStep = kThreads / vectors;
  const int ar0 = tid / vectors;
  const int ac = tid % vectors;

  auto issue_stage = [&](int ks, int buf) {
    const std::int64_t k_off = static_cast<std::int64_t>(ks) * BK;
#pragma unroll
    for (int i = 0; i < (kBM / kRowsPerStep); ++i) {
      const int ar = (i * kRowsPerStep) + ar0;
      const int ac_swz = ac ^ (ar & 7);
      if (ar < m) {
        const auto offset = static_cast<std::int64_t>(ar) * k + k_off + (ac << 3);
        if constexpr (kF32Act) {
          const auto* src = reinterpret_cast<const float4*>(static_cast<const float*>(a) + offset);
          auto* dst = reinterpret_cast<__nv_bfloat162*>(&smem_a[buf][ar][ac_swz]);
#pragma unroll
          for (int v = 0; v < 2; ++v) {
            const float4 f = src[v];
            dst[2 * v] = __float22bfloat162_rn(make_float2(f.x, f.y));
            dst[2 * v + 1] = __float22bfloat162_rn(make_float2(f.z, f.w));
          }
        } else {
          Mxfp8CpAsyncCg16(&smem_a[buf][ar][ac_swz], static_cast<const __nv_bfloat16*>(a) + offset);
        }
      } else {
        Mxfp8CpAsyncCg16Zero(&smem_a[buf][ar][ac_swz], a);
      }
    }
#pragma unroll
    for (int i = 0; i < (kBN / kRowsPerStep); ++i) {
      const int br = (i * kRowsPerStep) + ar0;
      const int bc_swz = ac ^ (br & 7);
      const int gn = n0 + br;
      if (gn < n) {
        auto* dst = &smem_b[buf][br][bc_swz];
        const auto* src = b + (static_cast<std::int64_t>(gn) * k) + k_off + (ac << 3);
        if constexpr (BK == 256) {
          const auto addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
          asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" ::"r"(addr), "l"(src)
                       : "memory");
        } else
          Mxfp8CpAsyncCg16(dst, src);
      } else {
        Mxfp8CpAsyncCg16Zero(&smem_b[buf][br][bc_swz], b);
      }
    }
    Mxfp8CpAsyncCommit();
  };

  const int preload = min(kStages - 1, num_k_stages);
  for (int p = 0; p < preload; ++p) {
    issue_stage(p, p);
  }

  constexpr int kMTiles = kBM / 16;
  float acc[kMTiles][kNTiles][4]{};

  for (int s = 0; s < num_k_stages; ++s) {
    const int next_s = s + (kStages - 1);
    if (next_s < num_k_stages) {
      issue_stage(next_s, next_s % kStages);
      Mxfp8CpAsyncWait<kStages - 1>();
    } else {
      Mxfp8CpAsyncWait<0>();
    }
    __syncthreads();

    const int buf = s % kStages;
#pragma unroll
    for (int kb = 0; kb < BK / 16; ++kb) {
      const int r = lane & 7;
      const int part = lane >> 3;
      const int br = warp * kNTiles * 8 + (part / 2 % kNTiles) * 8 + r;
      const auto bp = static_cast<std::uint32_t>(
          __cvta_generic_to_shared(&smem_b[buf][br][(2 * kb + (part & 1)) ^ r]));
      std::uint32_t bv[2 * kNTiles];
      if constexpr (kNTiles == 2) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(bv[0]), "=r"(bv[1]), "=r"(bv[2]), "=r"(bv[3])
                     : "r"(bp)
                     : "memory");
      } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(bv[0]), "=r"(bv[1])
                     : "r"(bp)
                     : "memory");
      }
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        const auto ap = static_cast<std::uint32_t>(__cvta_generic_to_shared(
            &smem_a[buf][mt * 16 + (lane & 15)][(2 * kb + (part >> 1)) ^ r]));
        std::uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(ap)
                     : "memory");
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          MmaBf16M16N8K16(acc[mt][nt], a0, a1, a2, a3, bv[2 * nt], bv[2 * nt + 1]);
        }
      }
    }

    __syncthreads();
  }

#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
    const int r0 = mt * 16 + g;
    const int r8 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int col = n0 + (((warp * kNTiles) + nt) * 8) + (l * 2);
      if (col < n) {
        if constexpr (kBf16Out) {
          auto* out = static_cast<__nv_bfloat16*>(d);
          if (r0 < m) {
            *reinterpret_cast<__nv_bfloat162*>(out + (static_cast<std::int64_t>(r0) * n) + col) =
                __float22bfloat162_rn(make_float2(acc[mt][nt][0], acc[mt][nt][1]));
          }
          if (r8 < m) {
            *reinterpret_cast<__nv_bfloat162*>(out + (static_cast<std::int64_t>(r8) * n) + col) =
                __float22bfloat162_rn(make_float2(acc[mt][nt][2], acc[mt][nt][3]));
          }
        } else {
          auto* out = static_cast<float*>(d);
          if (r0 < m) {
            out[(static_cast<std::int64_t>(r0) * n) + col] = acc[mt][nt][0];
            out[(static_cast<std::int64_t>(r0) * n) + col + 1] = acc[mt][nt][1];
          }
          if (r8 < m) {
            out[(static_cast<std::int64_t>(r8) * n) + col] = acc[mt][nt][2];
            out[(static_cast<std::int64_t>(r8) * n) + col + 1] = acc[mt][nt][3];
          }
        }
      }
    }
  }
  ggml_cuda_pdl_lc();
#else
  (void)a;
  (void)panels;
  (void)m;

  (void)k;
#endif
}

bool CompactDevice(int id) {
  const auto& dev = ggml_cuda_info().devices[id];
  return (execution::FeaturesForArch(static_cast<std::uint32_t>(dev.cc / 10)) &
          execution::kBf16Mma) != 0U;
}

std::expected<void, KernelFailure> LaunchCompact(LaunchContext& launch,
                                                 std::span<ggml_tensor* const> nodes) {
  const auto& dev = ggml_cuda_info().devices[launch.device()];
  CompactPanels panels{};
  int total = 0;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    panels.weight[i] = static_cast<const __nv_bfloat16*>(nodes[i]->src[0]->data);
    panels.out[i] = nodes[i]->data;
    panels.width[i] = static_cast<int>(nodes[i]->ne[0]);
    total += panels.width[i] / 32;
  }
  const auto* x = nodes.front()->src[1];
  const auto* a = x->data;
  const int m = static_cast<int>(x->ne[1]), k = static_cast<int>(x->ne[0]);
  const bool bf16 = nodes.front()->type == GGML_TYPE_BF16;
  const bool f32 = x->type == GGML_TYPE_F32;
  const bool grouped = nodes.size() > 1;
  const int sms = dev.nsm;
  const auto budget = dev.smpbo;
  const auto default_budget = dev.smpb;
  // Three panels at M32 and two at M64 both require the same opt-in capacity.
  constexpr auto wide_bytes = 3U * (32U + 32U) * 256U * sizeof(__nv_bfloat16);
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    const auto run = [&]<int BM, int BN, int BK, int Stages, bool Out, bool In>() {
      constexpr int bytes = Stages * (BM + BN) * BK * 2;
      constexpr auto kernel = Bf16CompactMmaKernel<BM, BN, Stages, Out, In, BK>;
      if (bytes > default_budget) {
        static std::array<std::once_flag, GGML_CUDA_MAX_DEVICES> flags;
        std::call_once(flags[static_cast<std::size_t>(ctx.device)], [] {
          CUDA_CHECK(cudaFuncSetAttribute(Bf16CompactMmaKernel<BM, BN, Stages, Out, In, BK>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        });
      }
      const unsigned blocks =
          static_cast<unsigned>(grouped ? total : 1 + (panels.width[0] - 1) / BN);
      const ggml_cuda_kernel_launch_params params(dim3(blocks), dim3(BN == 16 ? 64 : 128), bytes,
                                                  ctx.stream());
      ggml_cuda_kernel_launch(kernel, params, a, panels, m, k);
    };
    const auto tile = [&]<int BM, int BN, int BK, int Stages>() {
      if constexpr (BM == 16 && BK == 64) {
        if (f32) return run.template operator()<BM, BN, BK, Stages, false, true>();
      }
      if (bf16) return run.template operator()<BM, BN, BK, Stages, true, false>();
      run.template operator()<BM, BN, BK, Stages, false, false>();
    };
    if (!f32 && k % 256 == 0 && budget >= wide_bytes) {
      if (m <= 16)
        tile.template operator()<16, 32, 256, 3>();
      else if (m <= 32)
        tile.template operator()<32, 32, 256, 3>();
      else
        tile.template operator()<64, 32, 256, 2>();
    } else if (!f32 && m >= 9 && k % 128 == 0) {
      if (m <= 16)
        tile.template operator()<16, 32, 128, 3>();
      else if (m <= 32)
        tile.template operator()<32, 32, 128, 3>();
      else
        tile.template operator()<64, 32, 128, 2>();
    } else if (sms > 0 && (1 + (panels.width[0] - 1) / 64) >= sms)
      tile.template operator()<16, 64, 64, 2>();
    else if (sms > 0 && (1 + (panels.width[0] - 1) / 32) < sms)
      tile.template operator()<16, 16, 64, 2>();
    else
      tile.template operator()<16, 32, 64, 2>();
  });
}
}  // namespace

std::expected<void, KernelFailure> RunCompactSiblings(LaunchContext& launch,
                                                      std::span<ggml_tensor* const> nodes) {
  if (auto valid = CheckCompactSiblings(nodes); !valid) return valid;
  if (CompactDevice(launch.device())) return LaunchCompact(launch, nodes);
  for (auto* n : nodes)
    if (auto r = RunGemmBf16(launch, n); !r) return r;
  return {};
}

std::optional<std::expected<void, KernelFailure>> TryRunBf16CompactMma(LaunchContext& launch,
                                                                       ggml_tensor* node) {
  if (!CompactDevice(launch.device())) return std::nullopt;
  const ggml_tensor* weights = node->src[0];
  const ggml_tensor* x = node->src[1];
  const int k = static_cast<int>(weights->ne[0]);
  const int n = static_cast<int>(weights->ne[1]);
  const int m = static_cast<int>(x->ne[1]);
  if ((x->type == GGML_TYPE_F32 && (m > 16 || node->type == GGML_TYPE_BF16)) || m < 2 || m > 64 ||
      n < 512 || (n % 2) != 0 || k < 64 || (k % 64) != 0) {
    return std::nullopt;
  }
  if ((reinterpret_cast<std::uintptr_t>(weights->data) & 15U) != 0U ||
      (reinterpret_cast<std::uintptr_t>(x->data) & 15U) != 0U) {
    return std::nullopt;
  }
  if (m > 16 && k % 128 != 0) return std::nullopt;
  if (m <= 16 && (x->type == GGML_TYPE_F32 || k % 128 != 0 || (m < 9 && k % 256 != 0)) &&
      ggml_nbytes(weights) >= (128ULL << 20))
    return std::nullopt;
  return LaunchCompact(launch, std::span(&node, 1));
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

std::expected<void, KernelFailure> RunRelativeBias(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckRelativeBias(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const auto elements = ggml_nelements(node);
    constexpr int threads = 256;
    const ggml_tensor* table = node->src[0];
    const ggml_tensor* q_pos = node->src[1];
    const ggml_tensor* cell_pos = node->src[2];
    RelativeBiasKernel<<<static_cast<unsigned>((elements + threads - 1) / threads), threads, 0,
                         context.stream()>>>(
        static_cast<const std::uint32_t*>(table->data),
        static_cast<const std::int32_t*>(q_pos->data),
        static_cast<const std::int32_t*>(cell_pos->data), static_cast<std::uint32_t*>(node->data),
        elements, static_cast<int>(node->ne[0]), static_cast<int>(node->ne[1]),
        static_cast<int>(table->ne[0]), table->nb[0] / 4, table->nb[1] / 4, table->nb[2] / 4,
        q_pos->nb[0] / 4, cell_pos->nb[0] / 4);
  });
}

std::expected<void, KernelFailure> RunFwht(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckFwht(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* signs = node->src[1];
    const int block = LlmpOpInt(node, 0);
    const bool signs_after = LlmpOpInt(node, 1) != 0;
    const std::int64_t n_chunks = ggml_nelements(node) / block;
    const int n_blk = static_cast<int>(x->ne[0] / block);
    const float scale = 1.0f / std::sqrt(static_cast<float>(block));
    const float* signs_d = signs != nullptr ? static_cast<const float*>(signs->data) : nullptr;
    auto* dst_d = static_cast<float*>(node->data);
    if (x->type == GGML_TYPE_F32) {
      LaunchFwhtTyped<float>(context.stream(), static_cast<const float*>(x->data), dst_d, signs_d,
                             block, n_chunks, n_blk, scale, signs_after);
    } else {
      LaunchFwhtTyped<half>(context.stream(), static_cast<const half*>(x->data), dst_d, signs_d,
                            block, n_chunks, n_blk, scale, signs_after);
    }
  });
}

std::expected<void, KernelFailure> RunSwiGluSoftcap(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSwiGluSoftcap(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* gate = node->src[0];
    const ggml_tensor* up = node->src[1];
    const auto elements = ggml_nelements(node);
    const float gate_cap = LlmpOpFloat(node, 0);
    const float up_cap = LlmpOpFloat(node, 1);
    constexpr int threads = 256;
    SwiGluSoftcapKernel<<<static_cast<unsigned>((elements + threads - 1) / threads), threads, 0,
                          context.stream()>>>(
        static_cast<const float*>(gate->data), static_cast<const float*>(up->data),
        static_cast<float*>(node->data), elements, static_cast<int>(node->ne[0]),
        static_cast<int>(node->ne[1]), static_cast<int>(node->ne[2]), gate->nb[0] / 4,
        gate->nb[1] / 4, gate->nb[2] / 4, gate->nb[3] / 4, up->nb[0] / 4, up->nb[1] / 4,
        up->nb[2] / 4, up->nb[3] / 4, gate_cap, 1.0f / gate_cap, up_cap, 1.0f / up_cap);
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

std::expected<void, KernelFailure> RunCausalMaskElided(LaunchContext& /*launch*/,
                                                       ggml_tensor* node) {
  return CheckCausalMask(node);
}

namespace {

template <typename Bits>
__global__ void DecisionMaskKernel(const std::int32_t* __restrict__ q_tags,
                                   const std::int32_t* __restrict__ cell_tags,
                                   Bits* __restrict__ out, std::int64_t elements, int cells,
                                   int q_rows) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  const int row = static_cast<int>(i / cells);
  const int col = static_cast<int>(i - static_cast<std::int64_t>(row) * cells);
  const int owner_r = (row < q_rows) ? q_tags[(2 * row) + 0] : -1;
  const int q_r = (row < q_rows) ? q_tags[(2 * row) + 1] : -1;
  const int owner_c = cell_tags[(2 * col) + 0];
  const int q_c = cell_tags[(2 * col) + 1];
  const bool visible =
      (owner_r >= 0) && (owner_r == owner_c) && (q_r == -2 || q_c < 0 || q_r == q_c);
  if constexpr (sizeof(Bits) == 2) {
    out[i] = visible ? static_cast<Bits>(0x0000U) : static_cast<Bits>(0xFC00U);  // 0 / -inf F16
  } else {
    out[i] =
        visible ? static_cast<Bits>(0x00000000U) : static_cast<Bits>(0xFF800000U);  // 0 / -inf F32
  }
}

}  // namespace

std::expected<void, KernelFailure> RunDecisionMask(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckDecisionMask(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const auto elements = ggml_nelements(node);
    constexpr int threads = 256;
    const auto grid = static_cast<unsigned>((elements + threads - 1) / threads);
    const auto queue = [&]<typename Bits>() {
      DecisionMaskKernel<<<grid, threads, 0, context.stream()>>>(
          static_cast<const std::int32_t*>(node->src[0]->data),
          static_cast<const std::int32_t*>(node->src[1]->data), static_cast<Bits*>(node->data),
          elements, static_cast<int>(node->ne[0]), static_cast<int>(node->src[0]->ne[1]));
    };
    if (node->type == GGML_TYPE_F16)
      queue.template operator()<std::uint16_t>();
    else
      queue.template operator()<std::uint32_t>();
  });
}

std::expected<void, KernelFailure> RunDecisionMaskElided(LaunchContext& /*launch*/,
                                                         ggml_tensor* node) {
  return CheckDecisionMaskElided(node);
}

}  // namespace llmp::kernels::ggml
