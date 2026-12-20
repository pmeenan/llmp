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
#include "kernels/device/device_features.cuh"
#include "kernels/device/float_formats.cuh"
#include "kernels/ggml/capabilities.h"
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

__device__ __forceinline__ float WarpSum32(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

__device__ __forceinline__ float BlockMixDot4(float acc, float4 a, float4 b) {
  acc = fmaf(a.x, b.x, acc);
  acc = fmaf(a.y, b.y, acc);
  acc = fmaf(a.z, b.z, acc);
  acc = fmaf(a.w, b.w, acc);
  return acc;
}

__device__ __forceinline__ void BlockMixFma4(float4& acc, float wf, float4 x) {
  acc.x = fmaf(wf, x.x, acc.x);
  acc.y = fmaf(wf, x.y, acc.y);
  acc.z = fmaf(wf, x.z, acc.z);
  acc.w = fmaf(wf, x.w, acc.w);
}

struct BlockMixStaticSmem {
  float warp_ss[8][16];
  float warp_dot[8][4][16];
  float w_eff[4][16];
};

struct BlockMixClusterSmem {
  float warp_ss[2][16];
  float warp_dot[2][4][16];
  float w_eff[4][16];
  float out_warp_ss[2][4];
  float out_inv_rms[4];
};

constexpr int kBlockMixCluster = 4;
constexpr int kBlockMixClusterThreads = 64;  // 2 warps/CTA * 4 CTAs = 8 warps/row

// 4-CTA cluster variant of BlockMixKernel for small decode batches (rows <= 4):
// each CTA owns 2 of the 8 warps (64 of the 256 logical threads), caches its
// 1/4 slice of entries in dynamic shared memory (single global read), exchanges
// warp sums via DSMEM in exact warp order 0..7 (bit-identical to BlockMixKernel),
// and writes its 1/4 slice of outputs directly from shared memory.
__global__ void __launch_bounds__(kBlockMixClusterThreads)
    BlockMixClusterKernel(const float* entries, const float* queries, const float* partial,
                          float* __restrict__ out, int w, int n_entries, int total_n, int q,
                          std::int64_t e_s1, std::int64_t e_s2, float eps, bool preload_queries) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  ggml_cuda_pdl_lc();
  extern __shared__ float4 sh_e4[];
  __shared__ BlockMixClusterSmem st;

  const auto cluster = cooperative_groups::this_cluster();
  const unsigned rank = cluster.block_rank();
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;  // 0 or 1 within this CTA
  const int gtid = static_cast<int>(rank) * kBlockMixClusterThreads + tid;
  const std::int64_t r = static_cast<std::int64_t>(blockIdx.x / kBlockMixCluster);
  const float inv_w = 1.0f / static_cast<float>(w);
  const float inv_sqrt_w = rsqrtf(static_cast<float>(w));
  const int w4 = w >> 2;
  const int iters = (w4 + 255) >> 8;
  const std::int64_t e_s1_4 = e_s1 >> 2;
  const auto* row_e4 = reinterpret_cast<const float4*>(entries + r * e_s2);
  const auto* row_p4 =
      partial != nullptr ? reinterpret_cast<const float4*>(partial + r * w) : nullptr;
  const auto* q4 = reinterpret_cast<const float4*>(queries);

  // Cache query slices in scalar registers once across all total_n entries when
  // iters <= 3 (w <= 3072), eliminating redundant global/L1 loads without
  // dynamic array indexing (0 B stack frame). When queries are static weights,
  // preload them before ggml_cuda_pdl_sync() to overlap with the prior kernel.
  float4 qv0_0{};
  float4 qv0_1{};
  float4 qv0_2{};
  float4 qv1_0{};
  float4 qv1_1{};
  float4 qv1_2{};
  float4 qv2_0{};
  float4 qv2_1{};
  float4 qv2_2{};
  float4 qv3_0{};
  float4 qv3_1{};
  float4 qv3_2{};
  const bool cache_q = iters <= 3;
  const auto load_queries = [&]() {
    if (gtid < w4) {
      qv0_0 = q4[gtid];
      if (q > 1) qv1_0 = q4[static_cast<std::int64_t>(1) * w4 + gtid];
      if (q > 2) qv2_0 = q4[static_cast<std::int64_t>(2) * w4 + gtid];
      if (q > 3) qv3_0 = q4[static_cast<std::int64_t>(3) * w4 + gtid];
    }
    if (iters >= 2 && (gtid + 256) < w4) {
      const int c1 = gtid + 256;
      qv0_1 = q4[c1];
      if (q > 1) qv1_1 = q4[static_cast<std::int64_t>(1) * w4 + c1];
      if (q > 2) qv2_1 = q4[static_cast<std::int64_t>(2) * w4 + c1];
      if (q > 3) qv3_1 = q4[static_cast<std::int64_t>(3) * w4 + c1];
    }
    if (iters == 3 && (gtid + 512) < w4) {
      const int c2 = gtid + 512;
      qv0_2 = q4[c2];
      if (q > 1) qv1_2 = q4[static_cast<std::int64_t>(1) * w4 + c2];
      if (q > 2) qv2_2 = q4[static_cast<std::int64_t>(2) * w4 + c2];
      if (q > 3) qv3_2 = q4[static_cast<std::int64_t>(3) * w4 + c2];
    }
  };
  // Overlap static query L2 prefetch with the preceding kernel before PDL sync
  // without issuing LDG before ACQBULK (RE-069 / pdl_audit.py).
  if (cache_q && preload_queries && (gtid & 7) == 0) {
    if (gtid < w4) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + gtid));
      if (q > 1)
        asm volatile(
            "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(1) * w4 + gtid));
      if (q > 2)
        asm volatile(
            "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(2) * w4 + gtid));
      if (q > 3)
        asm volatile(
            "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(3) * w4 + gtid));
    }
    if (iters >= 2 && (gtid + 256) < w4) {
      const int c1 = gtid + 256;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + c1));
      if (q > 1)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(1) * w4 + c1));
      if (q > 2)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(2) * w4 + c1));
      if (q > 3)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(3) * w4 + c1));
    }
    if (iters == 3 && (gtid + 512) < w4) {
      const int c2 = gtid + 512;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + c2));
      if (q > 1)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(1) * w4 + c2));
      if (q > 2)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(2) * w4 + c2));
      if (q > 3)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(3) * w4 + c2));
    }
  }
  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");
  if (cache_q) {
    load_queries();
  }

  for (int i = 0; i < total_n; ++i) {
    const float4* ei = i < n_entries ? row_e4 + static_cast<std::int64_t>(i) * e_s1_4 : row_p4;
    float4* sh_i = sh_e4 + static_cast<std::int64_t>(i * iters) * kBlockMixClusterThreads;
    float ss = 0.0f;
    float dot0 = 0.0f;
    float dot1 = 0.0f;
    float dot2 = 0.0f;
    float dot3 = 0.0f;
    for (int iter = 0; iter < iters; ++iter) {
      const int c = gtid + (iter << 8);
      if (c < w4) {
        const float4 x = ei[c];
        sh_i[iter * kBlockMixClusterThreads + tid] = x;
        ss = BlockMixDot4(ss, x, x);
        {
          const float4 qv = cache_q ? (iter == 0 ? qv0_0 : (iter == 1 ? qv0_1 : qv0_2)) : q4[c];
          dot0 = BlockMixDot4(dot0, x, qv);
        }
        if (q > 1) {
          const float4 qv = cache_q ? (iter == 0 ? qv1_0 : (iter == 1 ? qv1_1 : qv1_2))
                                    : q4[static_cast<std::int64_t>(1) * w4 + c];
          dot1 = BlockMixDot4(dot1, x, qv);
        }
        if (q > 2) {
          const float4 qv = cache_q ? (iter == 0 ? qv2_0 : (iter == 1 ? qv2_1 : qv2_2))
                                    : q4[static_cast<std::int64_t>(2) * w4 + c];
          dot2 = BlockMixDot4(dot2, x, qv);
        }
        if (q > 3) {
          const float4 qv = cache_q ? (iter == 0 ? qv3_0 : (iter == 1 ? qv3_1 : qv3_2))
                                    : q4[static_cast<std::int64_t>(3) * w4 + c];
          dot3 = BlockMixDot4(dot3, x, qv);
        }
      }
    }
    ss = WarpSum32(ss);
    if (lane == 0) st.warp_ss[warp][i] = ss;
    {
      const float d = WarpSum32(dot0);
      if (lane == 0) st.warp_dot[warp][0][i] = d;
    }
    if (q > 1) {
      const float d = WarpSum32(dot1);
      if (lane == 0) st.warp_dot[warp][1][i] = d;
    }
    if (q > 2) {
      const float d = WarpSum32(dot2);
      if (lane == 0) st.warp_dot[warp][2][i] = d;
    }
    if (q > 3) {
      const float d = WarpSum32(dot3);
      if (lane == 0) st.warp_dot[warp][3][i] = d;
    }
  }
  __syncthreads();
  cluster.sync();

  if (warp == 0) {
    float inv_rms_lane = 0.0f;
    if (lane < total_n) {
      float total_ss = 0.0f;
#pragma unroll
      for (unsigned rk = 0; rk < static_cast<unsigned>(kBlockMixCluster); ++rk) {
        const auto* peer = cluster.map_shared_rank(&st, rk);
        total_ss += peer->warp_ss[0][lane];
        total_ss += peer->warp_ss[1][lane];
      }
      inv_rms_lane = rsqrtf(total_ss * inv_w + eps);
    }
    for (int k = 0; k < q; ++k) {
      float sc = -INFINITY;
      if (lane < total_n) {
        float total_dot = 0.0f;
#pragma unroll
        for (unsigned rk = 0; rk < static_cast<unsigned>(kBlockMixCluster); ++rk) {
          const auto* peer = cluster.map_shared_rank(&st, rk);
          total_dot += peer->warp_dot[0][k][lane];
          total_dot += peer->warp_dot[1][k][lane];
        }
        sc = (total_dot * inv_rms_lane) * inv_sqrt_w;
      }
      float m = sc;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off, 16));
      const float ex = lane < total_n ? expf(sc - m) : 0.0f;
      float sum = ex;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
      if (lane < total_n) {
        st.w_eff[k][lane] = (ex / sum) * inv_rms_lane;
      }
    }
  }
  __syncthreads();
  cluster.barrier_arrive();

  auto* row_o4 = reinterpret_cast<float4*>(out + (r * q) * w);
  for (int iter = 0; iter < iters; ++iter) {
    const int c = gtid + (iter << 8);
    if (c < w4) {
      float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int i = 0; i < total_n; ++i) {
        const float4 x =
            sh_e4[(static_cast<std::int64_t>(i * iters) + iter) * kBlockMixClusterThreads + tid];
        BlockMixFma4(acc0, st.w_eff[0][i], x);
        if (q > 1) BlockMixFma4(acc1, st.w_eff[1][i], x);
        if (q > 2) BlockMixFma4(acc2, st.w_eff[2][i], x);
        if (q > 3) BlockMixFma4(acc3, st.w_eff[3][i], x);
      }
      row_o4[c] = acc0;
      if (q > 1) row_o4[static_cast<std::int64_t>(1) * w4 + c] = acc1;
      if (q > 2) row_o4[static_cast<std::int64_t>(2) * w4 + c] = acc2;
      if (q > 3) row_o4[static_cast<std::int64_t>(3) * w4 + c] = acc3;
    }
  }
  cluster.barrier_wait();
#else
  (void)entries;
  (void)queries;
  (void)partial;
  (void)out;
  (void)w;
  (void)n_entries;
  (void)total_n;
  (void)q;
  (void)e_s1;
  (void)e_s2;
  (void)eps;
  (void)preload_queries;
  __trap();
#endif
}

// One 256-thread block per token row: computes unweighted RMS norms of all N
// entries and their query dot products in one pass (float4 when W % 4 == 0),
// a single block-wide reduction + softmax over N in shared memory, and the
// weighted sum over entries in one output pass. When `use_smem` is true, pass 1
// caches the row's entries in dynamic shared memory so pass 2 reads them from
// shared memory rather than a second global-memory pass.
template <bool kMultiQ>
__global__ void __launch_bounds__(256, 2)
    BlockMixKernel(const float* entries, const float* queries, const float* partial,
                   float* __restrict__ out, int w, int n_entries, int total_n, int q,
                   std::int64_t e_s1, std::int64_t e_s2, float eps, bool use_smem) {
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  extern __shared__ float4 sh_e4[];
  __shared__ BlockMixStaticSmem st;
  auto& warp_ss = st.warp_ss;
  auto& warp_dot = st.warp_dot;
  auto& w_eff = st.w_eff;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const std::int64_t r = blockIdx.x;
  const float inv_w = 1.0f / static_cast<float>(w);
  const float inv_sqrt_w = rsqrtf(static_cast<float>(w));
  const float* row_entries = entries + r * e_s2;
  const float* row_partial = partial != nullptr ? partial + r * w : nullptr;
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(entries) | reinterpret_cast<std::uintptr_t>(queries) |
      reinterpret_cast<std::uintptr_t>(out) |
      (partial != nullptr ? reinterpret_cast<std::uintptr_t>(partial) : 0U);
  const bool vec4 =
      ((w & 3) == 0) && ((e_s1 & 3) == 0) && ((e_s2 & 3) == 0) && ((align_mask & 15U) == 0);
  const bool smem = use_smem && vec4;

  if (vec4) {
    const int w4 = w >> 2;
    const std::int64_t e_s1_4 = e_s1 >> 2;
    const auto* row_e4 = reinterpret_cast<const float4*>(row_entries);
    const auto* row_p4 = reinterpret_cast<const float4*>(row_partial);
    const auto* q4 = reinterpret_cast<const float4*>(queries);
    constexpr int kRegVpt = 3;
    float4 q_reg[kRegVpt];
    const bool cache_q = (!kMultiQ) && (w4 <= kRegVpt * 256);
    if constexpr (!kMultiQ) {
      if (cache_q) {
#pragma unroll
        for (int it = 0; it < 3; ++it) {
          const int c = tid + (it * 256);
          if (c < w4) q_reg[it] = q4[c];
        }
      }
    }
    for (int i = 0; i < total_n; ++i) {
      const float4* ei = i < n_entries ? row_e4 + static_cast<std::int64_t>(i) * e_s1_4 : row_p4;
      float4* sh_i = smem ? sh_e4 + static_cast<std::int64_t>(i) * w4 : nullptr;
      float ss = 0.0f;
      float dot0 = 0.0f;
      float dot1 = 0.0f;
      float dot2 = 0.0f;
      float dot3 = 0.0f;
      if constexpr (!kMultiQ) {
        if (cache_q) {
#pragma unroll
          for (int it = 0; it < 3; ++it) {
            const int c = tid + (it * 256);
            if (c < w4) {
              const float4 x = ei[c];
              if (smem) sh_i[c] = x;
              ss = BlockMixDot4(ss, x, x);
              dot0 = BlockMixDot4(dot0, x, q_reg[it]);
            }
          }
        } else {
          for (int c = tid; c < w4; c += 256) {
            const float4 x = ei[c];
            if (smem) sh_i[c] = x;
            ss = BlockMixDot4(ss, x, x);
            dot0 = BlockMixDot4(dot0, x, q4[c]);
          }
        }
      } else {
        for (int c = tid; c < w4; c += 256) {
          const float4 x = ei[c];
          if (smem) sh_i[c] = x;
          ss = BlockMixDot4(ss, x, x);
          {
            const float4 qv = q4[c];
            dot0 = BlockMixDot4(dot0, x, qv);
          }
          if (q > 1) {
            const float4 qv = q4[static_cast<std::int64_t>(1) * w4 + c];
            dot1 = BlockMixDot4(dot1, x, qv);
          }
          if (q > 2) {
            const float4 qv = q4[static_cast<std::int64_t>(2) * w4 + c];
            dot2 = BlockMixDot4(dot2, x, qv);
          }
          if (q > 3) {
            const float4 qv = q4[static_cast<std::int64_t>(3) * w4 + c];
            dot3 = BlockMixDot4(dot3, x, qv);
          }
        }
      }
      ss = WarpSum32(ss);
      if (lane == 0) warp_ss[warp][i] = ss;
      {
        const float d = WarpSum32(dot0);
        if (lane == 0) warp_dot[warp][0][i] = d;
      }
      if constexpr (kMultiQ) {
        if (q > 1) {
          const float d = WarpSum32(dot1);
          if (lane == 0) warp_dot[warp][1][i] = d;
        }
        if (q > 2) {
          const float d = WarpSum32(dot2);
          if (lane == 0) warp_dot[warp][2][i] = d;
        }
        if (q > 3) {
          const float d = WarpSum32(dot3);
          if (lane == 0) warp_dot[warp][3][i] = d;
        }
      }
    }
  } else {
    for (int i = 0; i < total_n; ++i) {
      const float* ei =
          i < n_entries ? row_entries + static_cast<std::int64_t>(i) * e_s1 : row_partial;
      float ss = 0.0f;
      float dot0 = 0.0f;
      float dot1 = 0.0f;
      float dot2 = 0.0f;
      float dot3 = 0.0f;
      for (std::int64_t c = tid; c < w; c += 256) {
        const float x = ei[c];
        ss += x * x;
        dot0 += x * queries[c];
        if constexpr (kMultiQ) {
          if (q > 1) dot1 += x * queries[static_cast<std::int64_t>(1) * w + c];
          if (q > 2) dot2 += x * queries[static_cast<std::int64_t>(2) * w + c];
          if (q > 3) dot3 += x * queries[static_cast<std::int64_t>(3) * w + c];
        }
      }
      ss = WarpSum32(ss);
      if (lane == 0) warp_ss[warp][i] = ss;
      {
        const float d = WarpSum32(dot0);
        if (lane == 0) warp_dot[warp][0][i] = d;
      }
      if constexpr (kMultiQ) {
        if (q > 1) {
          const float d = WarpSum32(dot1);
          if (lane == 0) warp_dot[warp][1][i] = d;
        }
        if (q > 2) {
          const float d = WarpSum32(dot2);
          if (lane == 0) warp_dot[warp][2][i] = d;
        }
        if (q > 3) {
          const float d = WarpSum32(dot3);
          if (lane == 0) warp_dot[warp][3][i] = d;
        }
      }
    }
  }
  __syncthreads();

  if (warp == 0) {
    float inv_rms_lane = 0.0f;
    if (lane < total_n) {
      float total_ss = 0.0f;
#pragma unroll
      for (int wp = 0; wp < 8; ++wp) total_ss += warp_ss[wp][lane];
      inv_rms_lane = rsqrtf(total_ss * inv_w + eps);
    }
    const int q_lim = kMultiQ ? q : 1;
    for (int k = 0; k < q_lim; ++k) {
      float sc = -INFINITY;
      if (lane < total_n) {
        float total_dot = 0.0f;
#pragma unroll
        for (int wp = 0; wp < 8; ++wp) total_dot += warp_dot[wp][k][lane];
        sc = (total_dot * inv_rms_lane) * inv_sqrt_w;
      }
      float m = sc;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off, 16));
      const float ex = lane < total_n ? expf(sc - m) : 0.0f;
      float sum = ex;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
      if (lane < total_n) {
        w_eff[k][lane] = (ex / sum) * inv_rms_lane;
      }
    }
  }
  __syncthreads();

  float* row_out = out + (r * q) * w;
  if (vec4) {
    const int w4 = w >> 2;
    const std::int64_t e_s1_4 = e_s1 >> 2;
    const auto* row_e4 = reinterpret_cast<const float4*>(row_entries);
    const auto* row_p4 = reinterpret_cast<const float4*>(row_partial);
    auto* row_o4 = reinterpret_cast<float4*>(row_out);
    for (int c = tid; c < w4; c += 256) {
      float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int i = 0; i < total_n; ++i) {
        const float4 x =
            smem ? sh_e4[static_cast<std::int64_t>(i) * w4 + c]
                 : (i < n_entries ? row_e4[static_cast<std::int64_t>(i) * e_s1_4 + c] : row_p4[c]);
        BlockMixFma4(acc0, w_eff[0][i], x);
        if constexpr (kMultiQ) {
          if (q > 1) BlockMixFma4(acc1, w_eff[1][i], x);
          if (q > 2) BlockMixFma4(acc2, w_eff[2][i], x);
          if (q > 3) BlockMixFma4(acc3, w_eff[3][i], x);
        }
      }
      row_o4[c] = acc0;
      if constexpr (kMultiQ) {
        if (q > 1) row_o4[static_cast<std::int64_t>(1) * w4 + c] = acc1;
        if (q > 2) row_o4[static_cast<std::int64_t>(2) * w4 + c] = acc2;
        if (q > 3) row_o4[static_cast<std::int64_t>(3) * w4 + c] = acc3;
      }
    }
  } else {
    for (std::int64_t c = tid; c < w; c += 256) {
      float acc0 = 0.0f;
      float acc1 = 0.0f;
      float acc2 = 0.0f;
      float acc3 = 0.0f;
      for (int i = 0; i < total_n; ++i) {
        const float x =
            i < n_entries ? row_entries[static_cast<std::int64_t>(i) * e_s1 + c] : row_partial[c];
        acc0 += w_eff[0][i] * x;
        if constexpr (kMultiQ) {
          if (q > 1) acc1 += w_eff[1][i] * x;
          if (q > 2) acc2 += w_eff[2][i] * x;
          if (q > 3) acc3 += w_eff[3][i] * x;
        }
      }
      row_out[c] = acc0;
      if constexpr (kMultiQ) {
        if (q > 1) row_out[static_cast<std::int64_t>(1) * w + c] = acc1;
        if (q > 2) row_out[static_cast<std::int64_t>(2) * w + c] = acc2;
        if (q > 3) row_out[static_cast<std::int64_t>(3) * w + c] = acc3;
      }
    }
  }
}

__device__ __forceinline__ uint2 PackBf16x4(float x, float y, float z, float w) {
  const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(x, y));
  const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(z, w));
  uint2 out;
  std::memcpy(&out.x, &lo, sizeof(out.x));
  std::memcpy(&out.y, &hi, sizeof(out.y));
  return out;
}

struct BlockMixNormOutputs {
  const float* weight[4];
  float* f32_out[4];
  __nv_bfloat16* bf16_out[4];
  float norm_eps[4];
};

struct alignas(8) Bf16x4 {
  __nv_bfloat162 lo;
  __nv_bfloat162 hi;
};

__device__ __forceinline__ void StoreNormVec4(float4 h, float inv_rms, const float* weight,
                                              float* f32_out, __nv_bfloat16* bf16_out,
                                              std::int64_t r, int w, int c) {
  float4 y = make_float4(h.x * inv_rms, h.y * inv_rms, h.z * inv_rms, h.w * inv_rms);
  if (weight != nullptr) {
    const float4 wv = reinterpret_cast<const float4*>(weight)[c];
    y.x *= wv.x;
    y.y *= wv.y;
    y.z *= wv.z;
    y.w *= wv.w;
  }
  if (f32_out != nullptr) {
    reinterpret_cast<float4*>(f32_out + r * w)[c] = y;
  }
  if (bf16_out != nullptr) {
    reinterpret_cast<Bf16x4*>(bf16_out + r * w)[c] = Bf16x4{
        __float22bfloat162_rn(make_float2(y.x, y.y)), __float22bfloat162_rn(make_float2(y.z, y.w))};
  }
}

__device__ __forceinline__ void StoreNormScalar(float h, float inv_rms, const float* weight,
                                                float* f32_out, __nv_bfloat16* bf16_out,
                                                std::int64_t r, int w, std::int64_t c) {
  float y = h * inv_rms;
  if (weight != nullptr) y *= weight[c];
  if (f32_out != nullptr) f32_out[r * w + c] = y;
  if (bf16_out != nullptr) bf16_out[r * w + c] = __float2bfloat16_rn(y);
}

// 4-CTA cluster variant of BlockMix + RmsNorm(+Mul+Bf16) for small decode batches
// (rows <= 4): caches entries in dynamic shared memory, computes mixed outputs into
// sh_e4 (reusing the same shared buffer with max(total_n, q) slots), reduces each
// output's sum-of-squares across the cluster via DSMEM, and writes normalized
// F32 and/or BF16 outputs (and optionally the raw mix output when mix_out != nullptr).
template <bool kMultiQ>
__global__ void __launch_bounds__(kBlockMixClusterThreads, 4)
    BlockMixRmsNormClusterKernel(const float* entries, const float* queries, const float* partial,
                                 float* __restrict__ mix_out, BlockMixNormOutputs norm, int w,
                                 int n_entries, int total_n, int q, std::int64_t e_s1,
                                 std::int64_t e_s2, float eps, bool preload_queries) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  ggml_cuda_pdl_lc();
  extern __shared__ float4 sh_e4[];
  __shared__ BlockMixClusterSmem st;

  const auto cluster = cooperative_groups::this_cluster();
  const unsigned rank = cluster.block_rank();
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int gtid = static_cast<int>(rank) * kBlockMixClusterThreads + tid;
  const std::int64_t r = static_cast<std::int64_t>(blockIdx.x / kBlockMixCluster);
  const float inv_w = 1.0f / static_cast<float>(w);
  const float inv_sqrt_w = rsqrtf(static_cast<float>(w));
  const int w4 = w >> 2;
  const int iters = (w4 + 255) >> 8;
  const std::int64_t e_s1_4 = e_s1 >> 2;
  const auto* row_e4 = reinterpret_cast<const float4*>(entries + r * e_s2);
  const auto* row_p4 =
      partial != nullptr ? reinterpret_cast<const float4*>(partial + r * w) : nullptr;
  const auto* q4 = reinterpret_cast<const float4*>(queries);

  float4 qv0_0{};
  float4 qv0_1{};
  float4 qv0_2{};
  float4 qv0_3{};
  float4 qv1_0{};
  float4 qv1_1{};
  float4 qv1_2{};
  float4 qv2_0{};
  float4 qv2_1{};
  float4 qv2_2{};
  float4 qv3_0{};
  float4 qv3_1{};
  float4 qv3_2{};
  const bool cache_q = kMultiQ ? (iters <= 3) : (iters <= 4);
  const auto load_queries = [&]() {
    if (gtid < w4) {
      qv0_0 = q4[gtid];
      if constexpr (kMultiQ) {
        if (q > 1) qv1_0 = q4[static_cast<std::int64_t>(1) * w4 + gtid];
        if (q > 2) qv2_0 = q4[static_cast<std::int64_t>(2) * w4 + gtid];
        if (q > 3) qv3_0 = q4[static_cast<std::int64_t>(3) * w4 + gtid];
      }
    }
    if (iters >= 2 && (gtid + 256) < w4) {
      const int c1 = gtid + 256;
      qv0_1 = q4[c1];
      if constexpr (kMultiQ) {
        if (q > 1) qv1_1 = q4[static_cast<std::int64_t>(1) * w4 + c1];
        if (q > 2) qv2_1 = q4[static_cast<std::int64_t>(2) * w4 + c1];
        if (q > 3) qv3_1 = q4[static_cast<std::int64_t>(3) * w4 + c1];
      }
    }
    if (iters >= 3 && (gtid + 512) < w4) {
      const int c2 = gtid + 512;
      qv0_2 = q4[c2];
      if constexpr (kMultiQ) {
        if (q > 1) qv1_2 = q4[static_cast<std::int64_t>(1) * w4 + c2];
        if (q > 2) qv2_2 = q4[static_cast<std::int64_t>(2) * w4 + c2];
        if (q > 3) qv3_2 = q4[static_cast<std::int64_t>(3) * w4 + c2];
      }
    }
    if constexpr (!kMultiQ) {
      constexpr int kClusterStride = kBlockMixCluster * kBlockMixClusterThreads;
      if (iters == 4 && (gtid + (3 * kClusterStride)) < w4) {
        qv0_3 = q4[gtid + (3 * kClusterStride)];
      }
    }
  };
  if (cache_q && preload_queries && (gtid & 7) == 0) {
    if (gtid < w4) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + gtid));
      if constexpr (kMultiQ) {
        if (q > 1)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(1) * w4 + gtid));
        if (q > 2)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(2) * w4 + gtid));
        if (q > 3)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(3) * w4 + gtid));
      }
    }
    if (iters >= 2 && (gtid + 256) < w4) {
      const int c1 = gtid + 256;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + c1));
      if constexpr (kMultiQ) {
        if (q > 1)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(1) * w4 + c1));
        if (q > 2)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(2) * w4 + c1));
        if (q > 3)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(3) * w4 + c1));
      }
    }
    if (iters >= 3 && (gtid + 512) < w4) {
      const int c2 = gtid + 512;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + c2));
      if constexpr (kMultiQ) {
        if (q > 1)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(1) * w4 + c2));
        if (q > 2)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(2) * w4 + c2));
        if (q > 3)
          asm volatile(
              "prefetch.global.L2 [%0];" ::"l"(q4 + static_cast<std::int64_t>(3) * w4 + c2));
      }
    }
    if constexpr (!kMultiQ) {
      constexpr int kClusterStride = kBlockMixCluster * kBlockMixClusterThreads;
      if (iters == 4 && (gtid + (3 * kClusterStride)) < w4) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(q4 + gtid + (3 * kClusterStride)));
      }
    }
  }
  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");
  if (cache_q) {
    load_queries();
  }

  for (int i = 0; i < total_n; ++i) {
    const float4* ei = i < n_entries ? row_e4 + static_cast<std::int64_t>(i) * e_s1_4 : row_p4;
    float4* sh_i = sh_e4 + static_cast<std::int64_t>(i * iters) * kBlockMixClusterThreads;
    float ss = 0.0f;
    float dot0 = 0.0f;
    float dot1 = 0.0f;
    float dot2 = 0.0f;
    float dot3 = 0.0f;
    for (int iter = 0; iter < iters; ++iter) {
      const int c = gtid + (iter << 8);
      if (c < w4) {
        const float4 x = ei[c];
        sh_i[iter * kBlockMixClusterThreads + tid] = x;
        ss = BlockMixDot4(ss, x, x);
        {
          float4 qv;
          if (cache_q) {
            if constexpr (!kMultiQ) {
              qv = iter == 0 ? qv0_0 : (iter == 1 ? qv0_1 : (iter == 2 ? qv0_2 : qv0_3));
            } else {
              qv = iter == 0 ? qv0_0 : (iter == 1 ? qv0_1 : qv0_2);
            }
          } else {
            qv = q4[c];
          }
          dot0 = BlockMixDot4(dot0, x, qv);
        }
        if constexpr (kMultiQ) {
          if (q > 1) {
            const float4 qv = cache_q ? (iter == 0 ? qv1_0 : (iter == 1 ? qv1_1 : qv1_2))
                                      : q4[static_cast<std::int64_t>(1) * w4 + c];
            dot1 = BlockMixDot4(dot1, x, qv);
          }
          if (q > 2) {
            const float4 qv = cache_q ? (iter == 0 ? qv2_0 : (iter == 1 ? qv2_1 : qv2_2))
                                      : q4[static_cast<std::int64_t>(2) * w4 + c];
            dot2 = BlockMixDot4(dot2, x, qv);
          }
          if (q > 3) {
            const float4 qv = cache_q ? (iter == 0 ? qv3_0 : (iter == 1 ? qv3_1 : qv3_2))
                                      : q4[static_cast<std::int64_t>(3) * w4 + c];
            dot3 = BlockMixDot4(dot3, x, qv);
          }
        }
      }
    }
    ss = WarpSum32(ss);
    if (lane == 0) st.warp_ss[warp][i] = ss;
    {
      const float d = WarpSum32(dot0);
      if (lane == 0) st.warp_dot[warp][0][i] = d;
    }
    if constexpr (kMultiQ) {
      if (q > 1) {
        const float d = WarpSum32(dot1);
        if (lane == 0) st.warp_dot[warp][1][i] = d;
      }
      if (q > 2) {
        const float d = WarpSum32(dot2);
        if (lane == 0) st.warp_dot[warp][2][i] = d;
      }
      if (q > 3) {
        const float d = WarpSum32(dot3);
        if (lane == 0) st.warp_dot[warp][3][i] = d;
      }
    }
  }
  __syncthreads();
  cluster.sync();

  if (warp == 0) {
    float inv_rms_lane = 0.0f;
    if (lane < total_n) {
      float total_ss = 0.0f;
#pragma unroll
      for (unsigned rk = 0; rk < static_cast<unsigned>(kBlockMixCluster); ++rk) {
        const auto* peer = cluster.map_shared_rank(&st, rk);
        total_ss += peer->warp_ss[0][lane];
        total_ss += peer->warp_ss[1][lane];
      }
      inv_rms_lane = rsqrtf(total_ss * inv_w + eps);
    }
    const int q_lim = kMultiQ ? q : 1;
    for (int k = 0; k < q_lim; ++k) {
      float sc = -INFINITY;
      if (lane < total_n) {
        float total_dot = 0.0f;
#pragma unroll
        for (unsigned rk = 0; rk < static_cast<unsigned>(kBlockMixCluster); ++rk) {
          const auto* peer = cluster.map_shared_rank(&st, rk);
          total_dot += peer->warp_dot[0][k][lane];
          total_dot += peer->warp_dot[1][k][lane];
        }
        sc = (total_dot * inv_rms_lane) * inv_sqrt_w;
      }
      float m = sc;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off, 16));
      const float ex = lane < total_n ? expf(sc - m) : 0.0f;
      float sum = ex;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
      if (lane < total_n) {
        st.w_eff[k][lane] = (ex / sum) * inv_rms_lane;
      }
    }
  }
  // Local CTA sync suffices here: Phase 2 reads local st.w_eff and writes
  // non-aliasing st.out_warp_ss; the cluster.sync() below orders all peer reads
  // of st.warp_ss/st.warp_dot before exit and publishes st.out_warp_ss.
  __syncthreads();

  auto* row_mix4 = mix_out != nullptr ? reinterpret_cast<float4*>(mix_out + (r * q) * w) : nullptr;
  float4 acc0_0{};
  float4 acc0_1{};
  float4 acc0_2{};
  float4 acc0_3{};
  const bool keep_acc0_reg = !kMultiQ && iters <= 4;
  float out_ss0 = 0.0f;
  float out_ss1 = 0.0f;
  float out_ss2 = 0.0f;
  float out_ss3 = 0.0f;
  for (int iter = 0; iter < iters; ++iter) {
    const int c = gtid + (iter << 8);
    if (c < w4) {
      float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int i = 0; i < total_n; ++i) {
        const float4 x =
            sh_e4[(static_cast<std::int64_t>(i * iters) + iter) * kBlockMixClusterThreads + tid];
        BlockMixFma4(acc0, st.w_eff[0][i], x);
        if constexpr (kMultiQ) {
          if (q > 1) BlockMixFma4(acc1, st.w_eff[1][i], x);
          if (q > 2) BlockMixFma4(acc2, st.w_eff[2][i], x);
          if (q > 3) BlockMixFma4(acc3, st.w_eff[3][i], x);
        }
      }
      if (row_mix4 != nullptr) {
        row_mix4[c] = acc0;
        if constexpr (kMultiQ) {
          if (q > 1) row_mix4[static_cast<std::int64_t>(1) * w4 + c] = acc1;
          if (q > 2) row_mix4[static_cast<std::int64_t>(2) * w4 + c] = acc2;
          if (q > 3) row_mix4[static_cast<std::int64_t>(3) * w4 + c] = acc3;
        }
      }
      if constexpr (!kMultiQ) {
        if (keep_acc0_reg) {
          if (iter == 0) {
            acc0_0 = acc0;
          } else if (iter == 1) {
            acc0_1 = acc0;
          } else if (iter == 2) {
            acc0_2 = acc0;
          } else {
            acc0_3 = acc0;
          }
        } else {
          sh_e4[static_cast<std::int64_t>(iter) * kBlockMixClusterThreads + tid] = acc0;
        }
      } else {
        sh_e4[static_cast<std::int64_t>(iter) * kBlockMixClusterThreads + tid] = acc0;
      }
      out_ss0 += acc0.x * acc0.x + acc0.y * acc0.y + acc0.z * acc0.z + acc0.w * acc0.w;
      if constexpr (kMultiQ) {
        if (q > 1) {
          sh_e4[(static_cast<std::int64_t>(iters) + iter) * kBlockMixClusterThreads + tid] = acc1;
          out_ss1 += acc1.x * acc1.x + acc1.y * acc1.y + acc1.z * acc1.z + acc1.w * acc1.w;
        }
        if (q > 2) {
          sh_e4[(static_cast<std::int64_t>(2 * iters) + iter) * kBlockMixClusterThreads + tid] =
              acc2;
          out_ss2 += acc2.x * acc2.x + acc2.y * acc2.y + acc2.z * acc2.z + acc2.w * acc2.w;
        }
        if (q > 3) {
          sh_e4[(static_cast<std::int64_t>(3 * iters) + iter) * kBlockMixClusterThreads + tid] =
              acc3;
          out_ss3 += acc3.x * acc3.x + acc3.y * acc3.y + acc3.z * acc3.z + acc3.w * acc3.w;
        }
      }
    }
  }
  out_ss0 = WarpSum32(out_ss0);
  if (lane == 0) st.out_warp_ss[warp][0] = out_ss0;
  if constexpr (kMultiQ) {
    if (q > 1) {
      const float s = WarpSum32(out_ss1);
      if (lane == 0) st.out_warp_ss[warp][1] = s;
    }
    if (q > 2) {
      const float s = WarpSum32(out_ss2);
      if (lane == 0) st.out_warp_ss[warp][2] = s;
    }
    if (q > 3) {
      const float s = WarpSum32(out_ss3);
      if (lane == 0) st.out_warp_ss[warp][3] = s;
    }
  }
  __syncthreads();
  cluster.sync();

  if (warp == 0) {
    const int q_lim = kMultiQ ? q : 1;
    if (lane < q_lim) {
      float total_ss = 0.0f;
#pragma unroll
      for (unsigned rk = 0; rk < static_cast<unsigned>(kBlockMixCluster); ++rk) {
        const auto* peer = cluster.map_shared_rank(&st, rk);
        total_ss += peer->out_warp_ss[0][lane];
        total_ss += peer->out_warp_ss[1][lane];
      }
      float neps = norm.norm_eps[0];
      if constexpr (kMultiQ) {
        if (lane == 1)
          neps = norm.norm_eps[1];
        else if (lane == 2)
          neps = norm.norm_eps[2];
        else if (lane == 3)
          neps = norm.norm_eps[3];
      }
      st.out_inv_rms[lane] = rsqrtf(total_ss * inv_w + neps);
    }
  }
  __syncthreads();
  cluster.barrier_arrive();

  const float inv0 = st.out_inv_rms[0];
  const float inv1 = kMultiQ ? st.out_inv_rms[1] : 0.0f;
  const float inv2 = kMultiQ ? st.out_inv_rms[2] : 0.0f;
  const float inv3 = kMultiQ ? st.out_inv_rms[3] : 0.0f;
  for (int iter = 0; iter < iters; ++iter) {
    const int c = gtid + (iter << 8);
    if (c < w4) {
      float4 h0;
      if constexpr (!kMultiQ) {
        if (keep_acc0_reg) {
          h0 = iter == 0 ? acc0_0 : (iter == 1 ? acc0_1 : (iter == 2 ? acc0_2 : acc0_3));
        } else {
          h0 = sh_e4[static_cast<std::int64_t>(iter) * kBlockMixClusterThreads + tid];
        }
      } else {
        h0 = sh_e4[static_cast<std::int64_t>(iter) * kBlockMixClusterThreads + tid];
      }
      StoreNormVec4(h0, inv0, norm.weight[0], norm.f32_out[0], norm.bf16_out[0], r, w, c);
      if constexpr (kMultiQ) {
        if (q > 1) {
          const float4 h1 =
              sh_e4[(static_cast<std::int64_t>(iters) + iter) * kBlockMixClusterThreads + tid];
          StoreNormVec4(h1, inv1, norm.weight[1], norm.f32_out[1], norm.bf16_out[1], r, w, c);
        }
        if (q > 2) {
          const float4 h2 =
              sh_e4[(static_cast<std::int64_t>(2 * iters) + iter) * kBlockMixClusterThreads + tid];
          StoreNormVec4(h2, inv2, norm.weight[2], norm.f32_out[2], norm.bf16_out[2], r, w, c);
        }
        if (q > 3) {
          const float4 h3 =
              sh_e4[(static_cast<std::int64_t>(3 * iters) + iter) * kBlockMixClusterThreads + tid];
          StoreNormVec4(h3, inv3, norm.weight[3], norm.f32_out[3], norm.bf16_out[3], r, w, c);
        }
      }
    }
  }
  cluster.barrier_wait();
#else
  (void)entries;
  (void)queries;
  (void)partial;
  (void)mix_out;
  (void)norm;
  (void)w;
  (void)n_entries;
  (void)total_n;
  (void)q;
  (void)e_s1;
  (void)e_s2;
  (void)eps;
  (void)preload_queries;
  __trap();
#endif
}

template <bool kMultiQ>
__global__ void __launch_bounds__(256, 2)
    BlockMixRmsNormKernel(const float* entries, const float* queries, const float* partial,
                          float* __restrict__ mix_out, BlockMixNormOutputs norm, int w,
                          int n_entries, int total_n, int q, std::int64_t e_s1, std::int64_t e_s2,
                          float eps, bool use_smem, bool vec4_ok) {
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  extern __shared__ float4 sh_e4[];
  __shared__ BlockMixStaticSmem st;
  auto& warp_ss = st.warp_ss;
  auto& warp_dot = st.warp_dot;
  auto& w_eff = st.w_eff;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const std::int64_t r = blockIdx.x;
  const float inv_w = 1.0f / static_cast<float>(w);
  const float inv_sqrt_w = rsqrtf(static_cast<float>(w));
  const float* row_entries = entries + r * e_s2;
  const float* row_partial = partial != nullptr ? partial + r * w : nullptr;
  const bool vec4 = vec4_ok;
  const bool smem = use_smem && vec4;

  constexpr int kRegVpt = 3;
  float4 h0_reg[kRegVpt];
  const int w4_all = w >> 2;
  const bool reg_fast = (!kMultiQ) && vec4 && (w4_all <= kRegVpt * 256);
  if (vec4) {
    const int w4 = w4_all;
    const std::int64_t e_s1_4 = e_s1 >> 2;
    const auto* row_e4 = reinterpret_cast<const float4*>(row_entries);
    const auto* row_p4 = reinterpret_cast<const float4*>(row_partial);
    const auto* q4 = reinterpret_cast<const float4*>(queries);
    float4 q_reg[3];
    if constexpr (!kMultiQ) {
      if (reg_fast) {
#pragma unroll
        for (int it = 0; it < 3; ++it) {
          const int c = tid + (it * 256);
          if (c < w4) q_reg[it] = q4[c];
        }
      }
    }
    for (int i = 0; i < total_n; ++i) {
      const float4* ei = i < n_entries ? row_e4 + static_cast<std::int64_t>(i) * e_s1_4 : row_p4;
      float4* sh_i = smem ? sh_e4 + static_cast<std::int64_t>(i) * w4 : nullptr;
      float ss = 0.0f;
      float dot0 = 0.0f;
      float dot1 = 0.0f;
      float dot2 = 0.0f;
      float dot3 = 0.0f;
      if constexpr (!kMultiQ) {
        if (reg_fast) {
#pragma unroll
          for (int it = 0; it < 3; ++it) {
            const int c = tid + (it * 256);
            if (c < w4) {
              const float4 x = ei[c];
              if (smem) sh_i[c] = x;
              ss = BlockMixDot4(ss, x, x);
              dot0 = BlockMixDot4(dot0, x, q_reg[it]);
            }
          }
        } else {
          for (int c = tid; c < w4; c += 256) {
            const float4 x = ei[c];
            if (smem) sh_i[c] = x;
            ss = BlockMixDot4(ss, x, x);
            dot0 = BlockMixDot4(dot0, x, q4[c]);
          }
        }
      } else {
        for (int c = tid; c < w4; c += 256) {
          const float4 x = ei[c];
          if (smem) sh_i[c] = x;
          ss = BlockMixDot4(ss, x, x);
          {
            const float4 qv = q4[c];
            dot0 = BlockMixDot4(dot0, x, qv);
          }
          if (q > 1) {
            const float4 qv = q4[static_cast<std::int64_t>(1) * w4 + c];
            dot1 = BlockMixDot4(dot1, x, qv);
          }
          if (q > 2) {
            const float4 qv = q4[static_cast<std::int64_t>(2) * w4 + c];
            dot2 = BlockMixDot4(dot2, x, qv);
          }
          if (q > 3) {
            const float4 qv = q4[static_cast<std::int64_t>(3) * w4 + c];
            dot3 = BlockMixDot4(dot3, x, qv);
          }
        }
      }
      ss = WarpSum32(ss);
      if (lane == 0) warp_ss[warp][i] = ss;
      {
        const float d = WarpSum32(dot0);
        if (lane == 0) warp_dot[warp][0][i] = d;
      }
      if constexpr (kMultiQ) {
        if (q > 1) {
          const float d = WarpSum32(dot1);
          if (lane == 0) warp_dot[warp][1][i] = d;
        }
        if (q > 2) {
          const float d = WarpSum32(dot2);
          if (lane == 0) warp_dot[warp][2][i] = d;
        }
        if (q > 3) {
          const float d = WarpSum32(dot3);
          if (lane == 0) warp_dot[warp][3][i] = d;
        }
      }
    }
  } else {
    for (int i = 0; i < total_n; ++i) {
      const float* ei =
          i < n_entries ? row_entries + static_cast<std::int64_t>(i) * e_s1 : row_partial;
      float ss = 0.0f;
      float dot0 = 0.0f;
      float dot1 = 0.0f;
      float dot2 = 0.0f;
      float dot3 = 0.0f;
      for (std::int64_t c = tid; c < w; c += 256) {
        const float x = ei[c];
        ss += x * x;
        dot0 += x * queries[c];
        if constexpr (kMultiQ) {
          if (q > 1) dot1 += x * queries[static_cast<std::int64_t>(1) * w + c];
          if (q > 2) dot2 += x * queries[static_cast<std::int64_t>(2) * w + c];
          if (q > 3) dot3 += x * queries[static_cast<std::int64_t>(3) * w + c];
        }
      }
      ss = WarpSum32(ss);
      if (lane == 0) warp_ss[warp][i] = ss;
      {
        const float d = WarpSum32(dot0);
        if (lane == 0) warp_dot[warp][0][i] = d;
      }
      if constexpr (kMultiQ) {
        if (q > 1) {
          const float d = WarpSum32(dot1);
          if (lane == 0) warp_dot[warp][1][i] = d;
        }
        if (q > 2) {
          const float d = WarpSum32(dot2);
          if (lane == 0) warp_dot[warp][2][i] = d;
        }
        if (q > 3) {
          const float d = WarpSum32(dot3);
          if (lane == 0) warp_dot[warp][3][i] = d;
        }
      }
    }
  }
  __syncthreads();

  if (warp == 0) {
    float inv_rms_lane = 0.0f;
    if (lane < total_n) {
      float total_ss = 0.0f;
#pragma unroll
      for (int wp = 0; wp < 8; ++wp) total_ss += warp_ss[wp][lane];
      inv_rms_lane = rsqrtf(total_ss * inv_w + eps);
    }
    const int q_lim = kMultiQ ? q : 1;
    for (int k = 0; k < q_lim; ++k) {
      float sc = -INFINITY;
      if (lane < total_n) {
        float total_dot = 0.0f;
#pragma unroll
        for (int wp = 0; wp < 8; ++wp) total_dot += warp_dot[wp][k][lane];
        sc = (total_dot * inv_rms_lane) * inv_sqrt_w;
      }
      float m = sc;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off, 16));
      const float ex = lane < total_n ? expf(sc - m) : 0.0f;
      float sum = ex;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
      if (lane < total_n) {
        w_eff[k][lane] = (ex / sum) * inv_rms_lane;
      }
    }
  }
  __syncthreads();

  float* row_mix = mix_out != nullptr ? mix_out + (r * q) * w : nullptr;
  float out_ss0 = 0.0f;
  float out_ss1 = 0.0f;
  float out_ss2 = 0.0f;
  float out_ss3 = 0.0f;
  if (vec4) {
    const int w4 = w4_all;
    const std::int64_t e_s1_4 = e_s1 >> 2;
    const auto* row_e4 = reinterpret_cast<const float4*>(row_entries);
    const auto* row_p4 = reinterpret_cast<const float4*>(row_partial);
    auto* row_mix4 = reinterpret_cast<float4*>(row_mix);
    if constexpr (!kMultiQ) {
      if (reg_fast) {
#pragma unroll
        for (int it = 0; it < 3; ++it) {
          const int c = tid + (it * 256);
          if (c < w4) {
            float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int i = 0; i < total_n; ++i) {
              const float4 x =
                  smem ? sh_e4[static_cast<std::int64_t>(i) * w4 + c]
                       : (i < n_entries ? row_e4[static_cast<std::int64_t>(i) * e_s1_4 + c]
                                        : row_p4[c]);
              BlockMixFma4(acc0, w_eff[0][i], x);
            }
            if (row_mix4 != nullptr) row_mix4[c] = acc0;
            h0_reg[it] = acc0;
            out_ss0 += acc0.x * acc0.x + acc0.y * acc0.y + acc0.z * acc0.z + acc0.w * acc0.w;
          }
        }
      } else {
        for (int c = tid; c < w4; c += 256) {
          float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          for (int i = 0; i < total_n; ++i) {
            const float4 x =
                smem ? sh_e4[static_cast<std::int64_t>(i) * w4 + c]
                     : (i < n_entries ? row_e4[static_cast<std::int64_t>(i) * e_s1_4 + c]
                                      : row_p4[c]);
            BlockMixFma4(acc0, w_eff[0][i], x);
          }
          if (row_mix4 != nullptr) row_mix4[c] = acc0;
          if (smem) sh_e4[c] = acc0;
          out_ss0 += acc0.x * acc0.x + acc0.y * acc0.y + acc0.z * acc0.z + acc0.w * acc0.w;
        }
      }
    } else {
      for (int c = tid; c < w4; c += 256) {
        float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = 0; i < total_n; ++i) {
          const float4 x = smem ? sh_e4[static_cast<std::int64_t>(i) * w4 + c]
                                : (i < n_entries ? row_e4[static_cast<std::int64_t>(i) * e_s1_4 + c]
                                                 : row_p4[c]);
          BlockMixFma4(acc0, w_eff[0][i], x);
          if (q > 1) BlockMixFma4(acc1, w_eff[1][i], x);
          if (q > 2) BlockMixFma4(acc2, w_eff[2][i], x);
          if (q > 3) BlockMixFma4(acc3, w_eff[3][i], x);
        }
        if (row_mix4 != nullptr) {
          row_mix4[c] = acc0;
          if (q > 1) row_mix4[static_cast<std::int64_t>(1) * w4 + c] = acc1;
          if (q > 2) row_mix4[static_cast<std::int64_t>(2) * w4 + c] = acc2;
          if (q > 3) row_mix4[static_cast<std::int64_t>(3) * w4 + c] = acc3;
        }
        if (smem) sh_e4[c] = acc0;
        out_ss0 += acc0.x * acc0.x + acc0.y * acc0.y + acc0.z * acc0.z + acc0.w * acc0.w;
        if (q > 1) {
          if (smem) sh_e4[static_cast<std::int64_t>(1) * w4 + c] = acc1;
          out_ss1 += acc1.x * acc1.x + acc1.y * acc1.y + acc1.z * acc1.z + acc1.w * acc1.w;
        }
        if (q > 2) {
          if (smem) sh_e4[static_cast<std::int64_t>(2) * w4 + c] = acc2;
          out_ss2 += acc2.x * acc2.x + acc2.y * acc2.y + acc2.z * acc2.z + acc2.w * acc2.w;
        }
        if (q > 3) {
          if (smem) sh_e4[static_cast<std::int64_t>(3) * w4 + c] = acc3;
          out_ss3 += acc3.x * acc3.x + acc3.y * acc3.y + acc3.z * acc3.z + acc3.w * acc3.w;
        }
      }
    }
  } else {
    for (std::int64_t c = tid; c < w; c += 256) {
      float acc0 = 0.0f;
      float acc1 = 0.0f;
      float acc2 = 0.0f;
      float acc3 = 0.0f;
      for (int i = 0; i < total_n; ++i) {
        const float x =
            i < n_entries ? row_entries[static_cast<std::int64_t>(i) * e_s1 + c] : row_partial[c];
        acc0 += w_eff[0][i] * x;
        if constexpr (kMultiQ) {
          if (q > 1) acc1 += w_eff[1][i] * x;
          if (q > 2) acc2 += w_eff[2][i] * x;
          if (q > 3) acc3 += w_eff[3][i] * x;
        }
      }
      if (row_mix != nullptr) {
        row_mix[c] = acc0;
        if constexpr (kMultiQ) {
          if (q > 1) row_mix[static_cast<std::int64_t>(1) * w + c] = acc1;
          if (q > 2) row_mix[static_cast<std::int64_t>(2) * w + c] = acc2;
          if (q > 3) row_mix[static_cast<std::int64_t>(3) * w + c] = acc3;
        }
      }
      out_ss0 += acc0 * acc0;
      if constexpr (kMultiQ) {
        if (q > 1) out_ss1 += acc1 * acc1;
        if (q > 2) out_ss2 += acc2 * acc2;
        if (q > 3) out_ss3 += acc3 * acc3;
      }
    }
  }
  out_ss0 = WarpSum32(out_ss0);
  if (lane == 0) warp_ss[warp][0] = out_ss0;
  if constexpr (kMultiQ) {
    if (q > 1) {
      const float s = WarpSum32(out_ss1);
      if (lane == 0) warp_ss[warp][1] = s;
    }
    if (q > 2) {
      const float s = WarpSum32(out_ss2);
      if (lane == 0) warp_ss[warp][2] = s;
    }
    if (q > 3) {
      const float s = WarpSum32(out_ss3);
      if (lane == 0) warp_ss[warp][3] = s;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const int q_lim = kMultiQ ? q : 1;
    if (lane < q_lim) {
      float total_ss = 0.0f;
#pragma unroll
      for (int wp = 0; wp < 8; ++wp) total_ss += warp_ss[wp][lane];
      float neps = norm.norm_eps[0];
      if constexpr (kMultiQ) {
        if (lane == 1)
          neps = norm.norm_eps[1];
        else if (lane == 2)
          neps = norm.norm_eps[2];
        else if (lane == 3)
          neps = norm.norm_eps[3];
      }
      warp_dot[0][lane][0] = rsqrtf(total_ss * inv_w + neps);
    }
  }
  __syncthreads();

  const float inv0 = warp_dot[0][0][0];
  const float inv1 = kMultiQ ? warp_dot[0][1][0] : 0.0f;
  const float inv2 = kMultiQ ? warp_dot[0][2][0] : 0.0f;
  const float inv3 = kMultiQ ? warp_dot[0][3][0] : 0.0f;
  if (vec4) {
    const int w4 = w4_all;
    if constexpr (!kMultiQ) {
      if (reg_fast) {
#pragma unroll
        for (int it = 0; it < 3; ++it) {
          const int c = tid + (it * 256);
          if (c < w4) {
            StoreNormVec4(h0_reg[it], inv0, norm.weight[0], norm.f32_out[0], norm.bf16_out[0], r, w,
                          c);
          }
        }
        return;
      }
    }
    const std::int64_t e_s1_4 = e_s1 >> 2;
    const auto* row_e4 = reinterpret_cast<const float4*>(row_entries);
    const auto* row_p4 = reinterpret_cast<const float4*>(row_partial);
    const auto* row_mix4 = reinterpret_cast<const float4*>(row_mix);
    for (int c = tid; c < w4; c += 256) {
      float4 h0;
      float4 h1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 h2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 h3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (smem) {
        h0 = sh_e4[c];
        if constexpr (kMultiQ) {
          if (q > 1) h1 = sh_e4[static_cast<std::int64_t>(1) * w4 + c];
          if (q > 2) h2 = sh_e4[static_cast<std::int64_t>(2) * w4 + c];
          if (q > 3) h3 = sh_e4[static_cast<std::int64_t>(3) * w4 + c];
        }
      } else if (row_mix4 != nullptr) {
        h0 = row_mix4[c];
        if constexpr (kMultiQ) {
          if (q > 1) h1 = row_mix4[static_cast<std::int64_t>(1) * w4 + c];
          if (q > 2) h2 = row_mix4[static_cast<std::int64_t>(2) * w4 + c];
          if (q > 3) h3 = row_mix4[static_cast<std::int64_t>(3) * w4 + c];
        }
      } else {
        h0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = 0; i < total_n; ++i) {
          const float4 x =
              i < n_entries ? row_e4[static_cast<std::int64_t>(i) * e_s1_4 + c] : row_p4[c];
          const float wf0 = w_eff[0][i];
          h0.x += wf0 * x.x;
          h0.y += wf0 * x.y;
          h0.z += wf0 * x.z;
          h0.w += wf0 * x.w;
          if constexpr (kMultiQ) {
            if (q > 1) {
              const float wf = w_eff[1][i];
              h1.x += wf * x.x;
              h1.y += wf * x.y;
              h1.z += wf * x.z;
              h1.w += wf * x.w;
            }
            if (q > 2) {
              const float wf = w_eff[2][i];
              h2.x += wf * x.x;
              h2.y += wf * x.y;
              h2.z += wf * x.z;
              h2.w += wf * x.w;
            }
            if (q > 3) {
              const float wf = w_eff[3][i];
              h3.x += wf * x.x;
              h3.y += wf * x.y;
              h3.z += wf * x.z;
              h3.w += wf * x.w;
            }
          }
        }
      }
      StoreNormVec4(h0, inv0, norm.weight[0], norm.f32_out[0], norm.bf16_out[0], r, w, c);
      if constexpr (kMultiQ) {
        if (q > 1) {
          StoreNormVec4(h1, inv1, norm.weight[1], norm.f32_out[1], norm.bf16_out[1], r, w, c);
        }
        if (q > 2) {
          StoreNormVec4(h2, inv2, norm.weight[2], norm.f32_out[2], norm.bf16_out[2], r, w, c);
        }
        if (q > 3) {
          StoreNormVec4(h3, inv3, norm.weight[3], norm.f32_out[3], norm.bf16_out[3], r, w, c);
        }
      }
    }
  } else {
    for (std::int64_t c = tid; c < w; c += 256) {
      float h0 = 0.0f;
      float h1 = 0.0f;
      float h2 = 0.0f;
      float h3 = 0.0f;
      if (row_mix != nullptr) {
        h0 = row_mix[c];
        if constexpr (kMultiQ) {
          if (q > 1) h1 = row_mix[static_cast<std::int64_t>(1) * w + c];
          if (q > 2) h2 = row_mix[static_cast<std::int64_t>(2) * w + c];
          if (q > 3) h3 = row_mix[static_cast<std::int64_t>(3) * w + c];
        }
      } else {
        for (int i = 0; i < total_n; ++i) {
          const float x =
              i < n_entries ? row_entries[static_cast<std::int64_t>(i) * e_s1 + c] : row_partial[c];
          h0 += w_eff[0][i] * x;
          if constexpr (kMultiQ) {
            if (q > 1) h1 += w_eff[1][i] * x;
            if (q > 2) h2 += w_eff[2][i] * x;
            if (q > 3) h3 += w_eff[3][i] * x;
          }
        }
      }
      StoreNormScalar(h0, inv0, norm.weight[0], norm.f32_out[0], norm.bf16_out[0], r, w, c);
      if constexpr (kMultiQ) {
        if (q > 1) {
          StoreNormScalar(h1, inv1, norm.weight[1], norm.f32_out[1], norm.bf16_out[1], r, w, c);
        }
        if (q > 2) {
          StoreNormScalar(h2, inv2, norm.weight[2], norm.f32_out[2], norm.bf16_out[2], r, w, c);
        }
        if (q > 3) {
          StoreNormScalar(h3, inv3, norm.weight[3], norm.f32_out[3], norm.bf16_out[3], r, w, c);
        }
      }
    }
  }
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
    *dst = __uint_as_float(0x7fc00000u);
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

namespace {

// llmp.sample (T6a): a block a row of execution/sampling.h's SampleRow,
// for the same distribution. Each warp owns a contiguous segment of the
// row and reads it 32 logits at a time, so every walk that needs ID order
// (ties at a top-k or top-p boundary, the draw) ranks a warp's lanes by
// ballot after one prefix over the warps.
//   1. The row's maximum (its first occurrence: the greedy token), finite
//      count and whether a NaN or +infinity refuses it.
//   2. The natural logsumexp (float exponentials and lane sums, double
//      across lanes).
//   3. Top-k (1 < k < finite): a radix select of the k-th highest logit by
//      its ordered bits, counts a digit; ties to the lower ID.
//   4. min-p a threshold on the weight exp((x - max) / T), and each kept
//      weight in 2^-S fixed point (S = 63 - bit_width(row): no sum
//      overflows, and integer sums are exact in any order).
//   5. Top-p (p < 1): a radix select over the weights' bits by mass, for
//      the shortest highest-weight prefix whose mass reaches p of the kept
//      mass; ties to the lower ID.
//   6. One uniform number (Philox4x32-10, as UniformAt) times the kept mass
//      picks the token by inverse CDF in ID order.
// Every reduction runs in a fixed order, so a row's record is a function of
// the row, its parameters and the launch's blocks a row (XM6: a cluster of
// 8, 4 or 2, or one block; SampleClusterOf). The token, status, rank and
// top pairs are the same at every split (integer sums and ID-order walks);
// the logsumexp's double sums, and so the logprob, may differ in the last
// bits between splits, never within a fixed composition.
constexpr int kSampleThreads = 1024;
constexpr int kSampleWarps = kSampleThreads / 32;
constexpr int kSampleUnroll = 4;      // loads in flight a lane
constexpr int kSampleMassCopies = 8;  // per-lane copies against contention
constexpr unsigned kFullMask = 0xffffffffU;

struct SampleBlockSummary {
  double sum;
  float best;
  int best_index;
  float second;
  int second_index;
  unsigned finite;
  unsigned bad;
};

struct SampleShared {
  union {
    unsigned long long mass[kSampleMassCopies][256];
    struct {
      float val[kSampleWarps][kSampleTopMost];
      int id[kSampleWarps][kSampleTopMost];
    } warp_top;
  } scratch;
  unsigned int count[256];
  unsigned long long scan[kSampleWarps];
  double sums[kSampleWarps];
  float best[kSampleWarps];
  int best_index[kSampleWarps];
  float second[kSampleWarps];
  int second_index[kSampleWarps];
  unsigned warp_finite[kSampleWarps];
  unsigned warp_bad[kSampleWarps];
  SampleBlockSummary summary;
  SampleBlockSummary global_summary;
  double lse;
  unsigned long long select[2];
  // The token, and the top pairs gathered (T6a-3).
  int token;
  unsigned rank_out;
  int pair_id[kSampleTopMost];
  float pair_logit[kSampleTopMost];
  // A cluster's exchange (XM6): each block's value of a reduction, in one
  // of two slots by turn (a block writes a slot again only two cluster
  // barriers later, after every block has read it), the digit totals of a
  // radix pass, and the token a block's draw found (-1: none).
  unsigned long long exchange[2][2];
  unsigned long long digits[256];
  int found;
};

// A row's blocks (XM6): one block, or a thread-block cluster of kCluster
// blocks (sm_90 and later) that splits the row, each block a contiguous
// part in ID order, and exchanges its reductions through distributed
// shared memory at cluster barriers. A row's answer is the same at either:
// every combination runs in rank order, then in warp order.
template <int kCluster>
struct SampleBlocks {
  __device__ static unsigned Rank() {
    if constexpr (kCluster == 1) {
      return 0;
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      return cooperative_groups::this_cluster().block_rank();
#else
      __trap();
      return 0;
#endif
    }
  }
  __device__ static void Sync() {
    if constexpr (kCluster == 1) {
      __syncthreads();
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      cooperative_groups::this_cluster().sync();
#else
      __trap();
#endif
    }
  }
  template <typename T>
  __device__ static T* At(T* p, unsigned rank) {
    if constexpr (kCluster == 1) {
      return p;
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      return cooperative_groups::this_cluster().map_shared_rank(p, rank);
#else
      __trap();
      return p;
#endif
    }
  }
};

// Philox4x32-10 (Salmon et al., SC11; the same generator as
// execution::UniformAt): the two round multipliers and the two key-schedule
// increments (the golden ratio and sqrt(3) - 1, as 32-bit fractions).
constexpr unsigned long long kPhiloxMultiplier0 = 0xD2511F53ULL;
constexpr unsigned long long kPhiloxMultiplier1 = 0xCD9E8D57ULL;
constexpr std::uint32_t kPhiloxKeyIncrement0 = 0x9E3779B9U;
constexpr std::uint32_t kPhiloxKeyIncrement1 = 0xBB67AE85U;
// The F32 sign bit, for the order-preserving key flip.
constexpr std::uint32_t kSignBit = 0x80000000U;

__device__ __forceinline__ float NegativeInfinity() { return __int_as_float(0xff800000); }

// A float's bits, ordered as its value (for finite values); -0 is +0 (the
// host ranks them equal, ties to the lower ID). No fast-math folds the add.
__device__ __forceinline__ std::uint32_t OrderedBits(float v) {
  const std::uint32_t b = __float_as_uint(v + 0.0F);
  return (b & kSignBit) != 0 ? ~b : b | kSignBit;
}

__device__ double SampleUniform(const std::int32_t* p) {
  const auto w = [p](int i) { return static_cast<std::uint32_t>(p[i]); };
  // Counter (position, stream), key the seed: execution::UniformAt.
  std::uint32_t c0 = w(8), c1 = w(9), c2 = w(6), c3 = w(7);
  std::uint32_t k0 = w(4), k1 = w(5);
  for (int round = 0; round < 10; ++round) {
    const unsigned long long p0 = kPhiloxMultiplier0 * c0;
    const unsigned long long p1 = kPhiloxMultiplier1 * c2;
    const auto hi0 = static_cast<std::uint32_t>(p0 >> 32U);
    const auto lo0 = static_cast<std::uint32_t>(p0);
    const auto hi1 = static_cast<std::uint32_t>(p1 >> 32U);
    const auto lo1 = static_cast<std::uint32_t>(p1);
    const std::uint32_t n0 = hi1 ^ c1 ^ k0;
    const std::uint32_t n2 = hi0 ^ c3 ^ k1;
    c0 = n0;
    c1 = lo1;
    c2 = n2;
    c3 = lo0;
    k0 += kPhiloxKeyIncrement0;
    k1 += kPhiloxKeyIncrement1;
  }
  const unsigned long long bits = (static_cast<unsigned long long>(c0 >> 5U) << 26U) | (c1 >> 6U);
  return static_cast<double>(bits) * 0x1.0p-53;
}

// Block sums in a fixed order (thread 0 sums the warps' totals in order and
// broadcasts via scratch[0]).
template <typename T>
__device__ T SampleBlockSum(T v, T* scratch) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFullMask, v, o);
  __syncthreads();
  if ((threadIdx.x & 31U) == 0) scratch[threadIdx.x >> 5U] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    T total = 0;
    for (int i = 0; i < kSampleWarps; ++i) total += scratch[i];
    scratch[0] = total;
  }
  __syncthreads();
  return scratch[0];
}

__device__ __forceinline__ void MergeTop2(float& b0, int& i0, float& b1, int& i1, float ov0,
                                          int oi0, float ov1, int oi1) {
  if (ov0 > b0 || (ov0 == b0 && oi0 < i0)) {
    if (b0 > ov1 || (b0 == ov1 && i0 < oi1)) {
      b1 = b0;
      i1 = i0;
    } else {
      b1 = ov1;
      i1 = oi1;
    }
    b0 = ov0;
    i0 = oi0;
  } else if (oi0 != i0 && (ov0 > b1 || (ov0 == b1 && oi0 < i1))) {
    b1 = ov0;
    i1 = oi0;
  }
}

__device__ __forceinline__ void InsertSortedPair(float* vals, int* ids, unsigned count, float cv,
                                                 int ci) {
  unsigned pos = count - 1U;
  while (pos > 0U && (vals[pos - 1U] < cv || (vals[pos - 1U] == cv && ids[pos - 1U] > ci))) {
    vals[pos] = vals[pos - 1U];
    ids[pos] = ids[pos - 1U];
    --pos;
  }
  vals[pos] = cv;
  ids[pos] = ci;
}

template <int kCluster>
__global__ void __launch_bounds__(kSampleThreads)
    SampleRowsKernel(const float* __restrict__ x, int n, std::int64_t row_stride,
                     const std::int32_t* __restrict__ params, std::int32_t* __restrict__ out) {
  using Blocks = SampleBlocks<kCluster>;
  __shared__ SampleShared s;
  const unsigned row_index = blockIdx.x / static_cast<unsigned>(kCluster);
  const unsigned rank = Blocks::Rank();
  const float* row = x + static_cast<std::int64_t>(row_index) * row_stride;
  const std::int32_t* p = params + static_cast<std::int64_t>(row_index) * kSampleRowWords;
  std::int32_t* record = out + static_cast<std::int64_t>(row_index) * kSampleRecordWords;
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned warp = tid >> 5U;
  const unsigned below = (1U << lane) - 1U;  // the lanes before this one
  // Each warp of the row's blocks owns a contiguous segment (multiple of 128
  // floats = 32 float4s so aligned rows stay 16-byte aligned at every warp's
  // start), read 32 consecutive logits at a time in ID-order walks and 4
  // floats at a time in order-independent passes.
  constexpr int kRowWarps = kSampleWarps * kCluster;
  const int seg = (((n + kRowWarps - 1) / kRowWarps) + 127) / 128 * 128;
  const int wbegin = min(n, static_cast<int>((rank * kSampleWarps) + warp) * seg);
  const int wend = min(n, wbegin + seg);
  const float ninf = NegativeInfinity();
  const bool aligned = (reinterpret_cast<std::uintptr_t>(row) & 15U) == 0;
  const auto at = [&](int base) {
    return base + static_cast<int>(lane) < wend ? row[base + static_cast<int>(lane)] : ninf;
  };
  // Every logit of the warp's segment in ID order, `fn(v, base)` for 32 at
  // a time, with kSampleUnroll loads in flight a lane.
  const auto walk = [&](auto&& fn) {
    for (int base = wbegin; base < wend; base += 32 * kSampleUnroll) {
      float v[kSampleUnroll];
#pragma unroll
      for (int u = 0; u < kSampleUnroll; ++u) v[u] = at(base + (u * 32));
#pragma unroll
      for (int u = 0; u < kSampleUnroll; ++u) fn(v[u], base + (u * 32));
    }
  };
  // Order-independent vectorized walk over [wbegin, wend), calling fn(v, idx)
  // for every element in the warp's segment.
  const auto walk_vec = [&](auto&& fn) {
    int scalar_from = wbegin;
    if (aligned) {
      const int quads = (wend - wbegin) / 4;
      const auto* q = reinterpret_cast<const float4*>(row + wbegin);
      constexpr int kVecUnroll = 2;
      constexpr int kVecStep = 32 * kVecUnroll;
      int base = 0;
      for (; base + kVecStep <= quads; base += kVecStep) {
        float4 f[kVecUnroll];
#pragma unroll
        for (int u = 0; u < kVecUnroll; ++u) f[u] = q[base + (u * 32) + static_cast<int>(lane)];
#pragma unroll
        for (int u = 0; u < kVecUnroll; ++u) {
          const int idx = wbegin + (4 * (base + (u * 32) + static_cast<int>(lane)));
          fn(f[u].x, idx);
          fn(f[u].y, idx + 1);
          fn(f[u].z, idx + 2);
          fn(f[u].w, idx + 3);
        }
      }
      for (int j = base + static_cast<int>(lane); j < quads; j += 32) {
        const float4 f = q[j];
        const int idx = wbegin + (4 * j);
        fn(f.x, idx);
        fn(f.y, idx + 1);
        fn(f.z, idx + 2);
        fn(f.w, idx + 3);
      }
      scalar_from = wbegin + (4 * quads);
    }
    for (int i = scalar_from + static_cast<int>(lane); i < wend; i += 32) {
      fn(row[i], i);
    }
  };
  // The cluster's exchange: each block's two words (a block total) in this
  // turn's slot, then every block's in rank order. One cluster barrier a
  // turn; at one block, the block itself.
  unsigned turn = 0;
  const auto exchange = [&](unsigned long long w0, unsigned long long w1, auto&& fn) {
    const unsigned slot = turn++ & 1U;
    if (kCluster > 1) {
      if (tid == 0) {
        s.exchange[slot][0] = w0;
        s.exchange[slot][1] = w1;
      }
      Blocks::Sync();
      for (unsigned r = 0; r < static_cast<unsigned>(kCluster); ++r) {
        const unsigned long long* e = Blocks::At(&s.exchange[slot][0], r);
        fn(r, e[0], e[1]);
      }
    } else {
      fn(0U, w0, w1);
    }
  };
  // A sum over the row's blocks, in rank order.
  const auto row_sum = [&](auto block_total) {
    using T = decltype(block_total);
    T total = 0;
    unsigned long long bits = 0;
    if constexpr (sizeof(T) == 8) {
      memcpy(&bits, &block_total, 8);
    } else {
      bits = static_cast<unsigned long long>(block_total);
    }
    exchange(bits, 0, [&](unsigned /*r*/, unsigned long long w, unsigned long long /*w1*/) {
      T v;
      if constexpr (sizeof(T) == 8) {
        memcpy(&v, &w, 8);
      } else {
        v = static_cast<T>(w);
      }
      total += v;
    });
    return total;
  };
  if (tid == 0) s.found = -1;

  const auto top = static_cast<std::uint32_t>(p[11]);

  // 1+2. Single vectorized pass: maximum (and 2nd highest when top == 2),
  // online natural logsumexp, finite count, and refusals.
  const bool track_second = (top == 2U);
  float best = ninf;
  int best_index = 0x7fffffff;
  float second = ninf;
  int second_index = 0x7fffffff;
  float lane_sum = 0.0F;
  unsigned finite = 0;
  unsigned bad = 0;
  walk_vec([&](float v, int idx) {
    bad |= static_cast<unsigned>(isnan(v)) | static_cast<unsigned>(v == -ninf);
    if (v > ninf) {
      ++finite;
      if (v > best) {
        if (track_second) {
          second = best;
          second_index = best_index;
        }
        lane_sum = (best > ninf ? lane_sum * __expf(best - v) : 0.0F) + 1.0F;
        best = v;
        best_index = idx;
      } else {
        if (v == best && idx < best_index) {
          if (track_second) {
            second = best;
            second_index = best_index;
          }
          best_index = idx;
        } else if (track_second && (v > second || (v == second && idx < second_index))) {
          second = v;
          second_index = idx;
        }
        lane_sum += __expf(v - best);
      }
    }
  });
  // Warp reduction: top-1 (or top-2), rescaled FP32 sum, finite count, bad.
  float w_best = best;
  int w_best_idx = best_index;
  float w_second = second;
  int w_second_idx = second_index;
  for (int o = 16; o > 0; o >>= 1) {
    const float ov0 = __shfl_xor_sync(kFullMask, w_best, o);
    const int oi0 = __shfl_xor_sync(kFullMask, w_best_idx, o);
    if (track_second) {
      const float ov1 = __shfl_xor_sync(kFullMask, w_second, o);
      const int oi1 = __shfl_xor_sync(kFullMask, w_second_idx, o);
      MergeTop2(w_best, w_best_idx, w_second, w_second_idx, ov0, oi0, ov1, oi1);
    } else if (ov0 > w_best || (ov0 == w_best && oi0 < w_best_idx)) {
      w_best = ov0;
      w_best_idx = oi0;
    }
  }
  float scaled_sum = best > ninf ? lane_sum * __expf(best - w_best) : 0.0F;
  for (int o = 16; o > 0; o >>= 1) {
    scaled_sum += __shfl_xor_sync(kFullMask, scaled_sum, o);
    finite += __shfl_xor_sync(kFullMask, finite, o);
  }
  const unsigned w_bad = static_cast<unsigned>(__any_sync(kFullMask, bad != 0U));
  if (lane == 0) {
    s.best[warp] = w_best;
    s.best_index[warp] = w_best_idx;
    if (track_second) {
      s.second[warp] = w_second;
      s.second_index[warp] = w_second_idx;
    }
    s.sums[warp] = static_cast<double>(scaled_sum);
    s.warp_finite[warp] = finite;
    s.warp_bad[warp] = w_bad;
  }
  __syncthreads();
  // Block reduction in warp 0; thread 0 sums the 32 warp sums in double in
  // fixed warp order.
  if (tid < static_cast<unsigned>(kSampleWarps)) {
    float b_best = s.best[tid];
    int b_best_idx = s.best_index[tid];
    float b_second = track_second ? s.second[tid] : ninf;
    int b_second_idx = track_second ? s.second_index[tid] : 0x7fffffff;
    unsigned b_finite = s.warp_finite[tid];
    const unsigned b_bad = static_cast<unsigned>(__any_sync(kFullMask, s.warp_bad[tid] != 0U));
    for (int o = 16; o > 0; o >>= 1) {
      const float ov0 = __shfl_xor_sync(kFullMask, b_best, o);
      const int oi0 = __shfl_xor_sync(kFullMask, b_best_idx, o);
      if (track_second) {
        const float ov1 = __shfl_xor_sync(kFullMask, b_second, o);
        const int oi1 = __shfl_xor_sync(kFullMask, b_second_idx, o);
        MergeTop2(b_best, b_best_idx, b_second, b_second_idx, ov0, oi0, ov1, oi1);
      } else if (ov0 > b_best || (ov0 == b_best && oi0 < b_best_idx)) {
        b_best = ov0;
        b_best_idx = oi0;
      }
      b_finite += __shfl_xor_sync(kFullMask, b_finite, o);
    }
    if (tid == 0) {
      double b_sum = 0.0;
      for (int i = 0; i < kSampleWarps; ++i) {
        if (s.best[i] > ninf) {
          b_sum += s.sums[i] * static_cast<double>(expf(s.best[i] - b_best));
        }
      }
      s.summary = SampleBlockSummary{.sum = b_sum,
                                     .best = b_best,
                                     .best_index = b_best_idx,
                                     .second = b_second,
                                     .second_index = b_second_idx,
                                     .finite = b_finite,
                                     .bad = b_bad};
    }
  }
  if (kCluster > 1) {
    Blocks::Sync();
    if (tid == 0) {
      const SampleBlockSummary* m0 = Blocks::At(&s.summary, 0U);
      float g_best = m0->best;
      int g_best_index = m0->best_index;
      float g_second = m0->second;
      int g_second_index = m0->second_index;
      unsigned g_finite = m0->finite;
      unsigned g_bad = m0->bad;
      for (unsigned r = 1; r < static_cast<unsigned>(kCluster); ++r) {
        const SampleBlockSummary* m = Blocks::At(&s.summary, r);
        if (track_second) {
          MergeTop2(g_best, g_best_index, g_second, g_second_index, m->best, m->best_index,
                    m->second, m->second_index);
        } else if (m->best > g_best || (m->best == g_best && m->best_index < g_best_index)) {
          g_best = m->best;
          g_best_index = m->best_index;
        }
        g_finite += m->finite;
        g_bad |= m->bad;
      }
      if (rank == 0) {
        double total_sum = 0.0;
        for (unsigned r = 0; r < static_cast<unsigned>(kCluster); ++r) {
          const SampleBlockSummary* m = Blocks::At(&s.summary, r);
          if (m->best > ninf) {
            total_sum += m->sum * static_cast<double>(expf(m->best - g_best));
          }
        }
        s.lse = static_cast<double>(g_best) + log(total_sum);
      }
      s.global_summary = SampleBlockSummary{.sum = 0.0,
                                            .best = g_best,
                                            .best_index = g_best_index,
                                            .second = g_second,
                                            .second_index = g_second_index,
                                            .finite = g_finite,
                                            .bad = g_bad};
    }
    __syncthreads();
  } else {
    __syncthreads();
    if (tid == 0) {
      s.lse = static_cast<double>(s.summary.best) + log(s.summary.sum);
      s.global_summary = s.summary;
    }
    __syncthreads();
  }

  best = s.global_summary.best;
  best_index = s.global_summary.best_index;
  finite = s.global_summary.finite;
  bad = s.global_summary.bad;

  const float temperature = __int_as_float(p[0]);
  const auto top_k = static_cast<std::uint32_t>(p[1]);
  const float top_p = __int_as_float(p[2]);
  const float min_p = __int_as_float(p[3]);
  const int forced = p[10] < 0 ? -1 : p[10];
  const bool valid = isfinite(temperature) && temperature >= 0.0F && !isnan(top_p) &&
                     top_p > 0.0F && top_p <= 1.0F && !isnan(min_p) && min_p >= 0.0F &&
                     min_p <= 1.0F && top <= static_cast<std::uint32_t>(kSampleTopMost) &&
                     forced < n;
  // 1 + execution::SamplingError: kNoLogits, kInvalidLogits, kInvalidParams;
  // a forced token whose logit is not finite is kInvalidLogits (ScoreToken).
  int status = !valid ? 3 : bad != 0 ? 2 : finite == 0 ? 1 : 0;
  if (status == 0 && forced >= 0 && !(row[forced] > ninf)) status = 2;
  if (status != 0) {
    // The same status at every block of the row: its inputs are the row's.
    if (rank == 0) {
      for (unsigned i = tid; i < static_cast<unsigned>(kSampleRecordWords); i += kSampleThreads) {
        record[i] = i == 1 ? status : 0;
      }
    }
    if (kCluster > 1) Blocks::Sync();  // no block leaves while another reads its exchange
    return;
  }

  // The row's exclusive prefix of a per-warp count, in block then warp
  // order, and the row's total.
  struct Prefix {
    unsigned long long before;
    unsigned long long total;
  };
  const auto warp_prefix = [&](unsigned long long count) {
    __syncthreads();
    if (lane == 0) s.scan[warp] = count;
    __syncthreads();
    unsigned long long before = 0;
    unsigned long long block = 0;
    for (unsigned i = 0; i < static_cast<unsigned>(kSampleWarps); ++i) {
      if (i < warp) before += s.scan[i];
      block += s.scan[i];
    }
    unsigned long long total = block;
    if (kCluster > 1) {
      total = 0;
      exchange(block, 0, [&](unsigned r, unsigned long long w, unsigned long long /*w1*/) {
        if (r < rank) before += w;
        total += w;
      });
    }
    return Prefix{.before = before, .total = total};
  };
  // A radix pass's digit totals over the row's blocks into s.digits (a
  // block's own `local` counts at one block), then the barrier that lets
  // every block reuse its counts.
  const auto row_digits = [&](auto* local) {
    __syncthreads();
    if (kCluster > 1) {
      Blocks::Sync();
      if (tid < 256) {
        unsigned long long total = 0;
        for (unsigned r = 0; r < static_cast<unsigned>(kCluster); ++r)
          total += Blocks::At(local, r)[tid];
        s.digits[tid] = total;
      }
      Blocks::Sync();
    } else if (tid < 256) {
      s.digits[tid] = local[tid];
    }
    __syncthreads();
  };
  // The k-th highest finite logit's ordered bits (1 < k < finite) by a
  // radix select, counts a digit: `tau`, how many equal to it are kept (the
  // lowest IDs, `need`), and the equal ones in the warps before this one.
  struct Boundary {
    std::uint32_t tau = 0;
    std::uint32_t need = 0;
    unsigned long long before = 0;
  };
  const auto select = [&](std::uint32_t k) {
    std::uint32_t prefix = 0;
    std::uint32_t mask = 0;
    std::uint32_t remaining = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (tid < 256) s.count[tid] = 0;
      __syncthreads();
      walk([&](float v, int /*base*/) {
        const std::uint32_t key = OrderedBits(v);
        const bool take = v > ninf && (key & mask) == prefix;
        const unsigned bin = take ? (key >> static_cast<unsigned>(shift)) & 255U : 256U;
        const unsigned peers = __match_any_sync(kFullMask, bin);
        if (take && lane == static_cast<unsigned>(__ffs(peers) - 1)) {
          atomicAdd(&s.count[bin], static_cast<unsigned>(__popc(peers)));
        }
      });
      row_digits(s.count);
      if (tid == 0) {
        std::uint32_t cumulative = 0;
        int d = 255;
        for (; d > 0; --d) {
          if (cumulative + s.digits[d] >= remaining) break;
          cumulative += static_cast<std::uint32_t>(s.digits[d]);
        }
        s.select[0] = static_cast<unsigned long long>(d);
        s.select[1] = cumulative;
      }
      __syncthreads();
      remaining -= static_cast<std::uint32_t>(s.select[1]);
      prefix |= static_cast<std::uint32_t>(s.select[0]) << static_cast<unsigned>(shift);
      mask |= 255U << static_cast<unsigned>(shift);
      __syncthreads();
    }
    Boundary found{.tau = prefix, .need = remaining, .before = 0};
    unsigned long long equal = 0;
    walk([&](float v, int /*base*/) {
      equal += static_cast<unsigned long long>(
          __popc(__ballot_sync(kFullMask, v > ninf && OrderedBits(v) == found.tau)));
    });
    found.before = warp_prefix(equal).before;
    return found;
  };
  // Whether a boundary keeps this lane's logit, for 32 logits of the warp
  // at once; `seen` counts the warp's ties at the boundary so far
  // (warp-uniform).
  const auto within = [&](const Boundary& b, float v, unsigned long long& seen) {
    const std::uint32_t key = OrderedBits(v);
    const bool tie = v > ninf && key == b.tau;
    const unsigned ties = __ballot_sync(kFullMask, tie);
    const unsigned long long rank_of = seen + static_cast<unsigned>(__popc(ties & below));
    seen += static_cast<unsigned>(__popc(ties));
    return v > ninf && (key > b.tau || (tie && rank_of < b.need));
  };

  // The token: forced, the most likely (temperature 0 or top-k 1), or drawn.
  int token = forced >= 0 ? forced : best_index;
  if (forced < 0 && temperature != 0.0F && top_k != 1) {
    // 3. Top-k's boundary.
    const bool topk = top_k != 0 && top_k < finite;
    Boundary kb{};
    if (topk) kb = select(top_k);

    // 4. Weights, kept by top-k and min-p, in fixed point.
    const int scale_bits = 63 - (32 - __clz(n));
    const float scale = ldexpf(1.0F, scale_bits);
    const float inverse = 1.0F / temperature;
    // This lane's logit's fixed-point weight if top-k and min-p keep it,
    // else 0, for 32 logits of the warp at once.
    const auto kept = [&](float v, unsigned long long& seen, float& weight) -> unsigned long long {
      weight = 0;
      bool keep = v > ninf;
      if (topk) keep = within(kb, v, seen);
      if (!keep) return 0;
      const float d = v - best;
      weight = d == 0.0F ? 1.0F : expf(d * inverse);
      if (weight < min_p) return 0;
      return __float2ull_rz(weight * scale);
    };
    // 5. Top-p's boundary: the weight bits `omega` and how many equal to it
    // are kept (the lowest IDs).
    const bool nucleus = top_p < 1.0F;
    std::uint32_t omega = 0;
    unsigned long long need_eq2 = 0;
    unsigned long long eq2_before = 0;
    if (nucleus) {
      unsigned long long own = 0;
      {
        unsigned long long seen = kb.before;
        walk([&](float v, int /*base*/) {
          float w = 0;
          own += kept(v, seen, w);
        });
      }
      unsigned long long total = SampleBlockSum(own, s.scan);
      if (kCluster > 1) total = row_sum(total);
      const double target = static_cast<double>(top_p) * static_cast<double>(total);
      unsigned long long remaining = static_cast<unsigned long long>(ceil(target));
      remaining = remaining < 1 ? 1 : remaining > total ? total : remaining;
      std::uint32_t prefix = 0;
      std::uint32_t mask = 0;
      for (int shift = 24; shift >= 0; shift -= 8) {
        for (unsigned i = tid; i < kSampleMassCopies * 256; i += kSampleThreads) {
          (&s.scratch.mass[0][0])[i] = 0;
        }
        __syncthreads();
        unsigned long long seen = kb.before;
        walk([&](float v, int /*base*/) {
          float w = 0;
          const unsigned long long f = kept(v, seen, w);
          const std::uint32_t bits = __float_as_uint(w);
          if (f != 0 && (bits & mask) == prefix) {
            atomicAdd(&s.scratch.mass[lane % kSampleMassCopies]
                                     [(bits >> static_cast<unsigned>(shift)) & 255U],
                      f);
          }
        });
        __syncthreads();
        if (tid < 256) {
          unsigned long long m = s.scratch.mass[0][tid];
          for (int c = 1; c < kSampleMassCopies; ++c) m += s.scratch.mass[c][tid];
          s.scratch.mass[0][tid] = m;
        }
        row_digits(&s.scratch.mass[0][0]);
        if (tid == 0) {
          unsigned long long cumulative = 0;
          int d = 255;
          for (; d > 0; --d) {
            if (cumulative + s.digits[d] >= remaining) break;
            cumulative += s.digits[d];
          }
          s.select[0] = static_cast<unsigned long long>(d);
          s.select[1] = cumulative;
        }
        __syncthreads();
        remaining -= s.select[1];
        prefix |= static_cast<std::uint32_t>(s.select[0]) << static_cast<unsigned>(shift);
        mask |= 255U << static_cast<unsigned>(shift);
        __syncthreads();
      }
      omega = prefix;
      const unsigned long long each = __float2ull_rz(__uint_as_float(omega) * scale);
      need_eq2 = each == 0 ? 0 : (remaining + each - 1) / each;
      unsigned long long equal = 0;
      unsigned long long seen = kb.before;
      walk([&](float v, int /*base*/) {
        float w = 0;
        const unsigned long long f = kept(v, seen, w);
        equal += static_cast<unsigned long long>(
            __popc(__ballot_sync(kFullMask, f != 0 && __float_as_uint(w) == omega)));
      });
      eq2_before = warp_prefix(equal).before;
    }

    // 6. The draw: the kept mass in ID order, and the token one uniform
    // number's share of it falls on.
    const auto final_weight = [&](float v, unsigned long long& seen,
                                  unsigned long long& seen2) -> unsigned long long {
      float w = 0;
      const unsigned long long f = kept(v, seen, w);
      if (!nucleus) return f;
      const std::uint32_t bits = __float_as_uint(w);
      const bool tie = f != 0 && bits == omega;
      const unsigned ties = __ballot_sync(kFullMask, tie);
      const unsigned long long rank_of = seen2 + static_cast<unsigned>(__popc(ties & below));
      seen2 += static_cast<unsigned>(__popc(ties));
      return f != 0 && (bits > omega || (tie && rank_of < need_eq2)) ? f : 0;
    };
    unsigned long long own = 0;
    {
      unsigned long long seen = kb.before;
      unsigned long long seen2 = eq2_before;
      walk([&](float v, int /*base*/) { own += final_weight(v, seen, seen2); });
    }
    for (int o = 16; o > 0; o >>= 1) own += __shfl_xor_sync(kFullMask, own, o);
    const Prefix mass = warp_prefix(own);
    const unsigned long long before = mass.before;
    const unsigned long long total = mass.total;
    const double u = SampleUniform(p);
    unsigned long long target = static_cast<unsigned long long>(u * static_cast<double>(total));
    if (target >= total) target = total - 1;  // total > 0: the most likely token is always kept
    if (own != 0 && target >= before && target - before < own) {
      unsigned long long cumulative = before;
      unsigned long long seen = kb.before;
      unsigned long long seen2 = eq2_before;
      for (int base = wbegin; base < wend; base += 32) {
        const unsigned long long f = final_weight(at(base), seen, seen2);
        unsigned long long inclusive = f;
        for (int o = 1; o < 32; o <<= 1) {
          const unsigned long long m = __shfl_up_sync(kFullMask, inclusive, o);
          if (lane >= static_cast<unsigned>(o)) inclusive += m;
        }
        const unsigned hit = __ballot_sync(kFullMask, f != 0 && target < cumulative + inclusive);
        if (hit != 0) {
          if (lane == static_cast<unsigned>(__ffs(hit) - 1))
            s.found = base + static_cast<int>(lane);
          break;
        }
        cumulative += __shfl_sync(kFullMask, inclusive, 31);
      }
    }
    // The block whose warp holds the draw found it (one warp of the row);
    // the most likely token otherwise: a token is always chosen.
    __syncthreads();
    const int mine = s.found;
    exchange(static_cast<std::uint32_t>(mine), 0,
             [&](unsigned /*r*/, unsigned long long w, unsigned long long /*w1*/) {
               const auto f = static_cast<int>(static_cast<std::uint32_t>(w));
               if (f >= 0) token = f;
             });
  }
  const float logit = row[token];

  // 7. The scores asked for (T6a-3): the token's rank and the `top` most
  // likely finite logits, more likely first, ties to the lower ID.
  unsigned rank_out = 0;
  const unsigned count = top < finite ? top : finite;
  if (top != 0) {
    const bool need_above = (logit < best);
    if (count == 1U || (count == 2U && track_second)) {
      if (need_above) {
        unsigned above = 0;
        walk_vec([&](float v, int /*idx*/) { above += static_cast<unsigned>(v > logit); });
        above = SampleBlockSum(above, s.warp_finite);
        if (kCluster > 1) above = row_sum(above);
        rank_out = 1U + above;
      } else {
        rank_out = 1U;
      }
      if (tid == 0 && rank == 0) {
        s.pair_id[0] = best_index;
        s.pair_logit[0] = best;
        if (count == 2U) {
          s.pair_id[1] = s.global_summary.second_index;
          s.pair_logit[1] = s.global_summary.second;
        }
        s.rank_out = rank_out;
      }
    } else {
      // Single vectorized pass for top > 2 (or count > 2): each warp maintains
      // its exact top-`count` in s.scratch.warp_top (unioned with
      // s.scratch.mass) and simultaneously counts `above` when needed.
      __syncthreads();
      if (lane < count) {
        s.scratch.warp_top.val[warp][lane] = ninf;
        s.scratch.warp_top.id[warp][lane] = 0x7fffffff;
      }
      __syncwarp(kFullMask);
      float cutoff = ninf;
      int cutoff_id = 0x7fffffff;
      unsigned above = 0;
      const auto push_warp_top = [&](float v, int idx) {
        const bool cand = (v > ninf) && (v > cutoff || (v == cutoff && idx < cutoff_id));
        unsigned mask = __ballot_sync(kFullMask, cand);
        while (mask != 0U) {
          const int src = __ffs(static_cast<int>(mask)) - 1;
          mask &= mask - 1U;
          const float cv = __shfl_sync(kFullMask, v, src);
          const int ci = __shfl_sync(kFullMask, idx, src);
          if (cv > cutoff || (cv == cutoff && ci < cutoff_id)) {
            float new_cutoff = cutoff;
            int new_cutoff_id = cutoff_id;
            if (lane == 0U) {
              InsertSortedPair(s.scratch.warp_top.val[warp], s.scratch.warp_top.id[warp], count, cv,
                               ci);
              new_cutoff = s.scratch.warp_top.val[warp][count - 1U];
              new_cutoff_id = s.scratch.warp_top.id[warp][count - 1U];
            }
            cutoff = __shfl_sync(kFullMask, new_cutoff, 0);
            cutoff_id = __shfl_sync(kFullMask, new_cutoff_id, 0);
          }
        }
      };
      int scalar_from = wbegin;
      if (aligned) {
        const int quads = (wend - wbegin) / 4;
        const auto* q = reinterpret_cast<const float4*>(row + wbegin);
        for (int base = 0; base < quads; base += 32) {
          const int j = base + static_cast<int>(lane);
          const bool ok = j < quads;
          const float4 f = ok ? q[j] : make_float4(ninf, ninf, ninf, ninf);
          const int idx = wbegin + (4 * j);
          if (need_above && ok) {
            above += static_cast<unsigned>(f.x > logit) + static_cast<unsigned>(f.y > logit) +
                     static_cast<unsigned>(f.z > logit) + static_cast<unsigned>(f.w > logit);
          }
          push_warp_top(f.x, idx);
          push_warp_top(f.y, idx + 1);
          push_warp_top(f.z, idx + 2);
          push_warp_top(f.w, idx + 3);
        }
        scalar_from = wbegin + (4 * quads);
      }
      for (int base = scalar_from; base < wend; base += 32) {
        const int idx = base + static_cast<int>(lane);
        const float v = idx < wend ? row[idx] : ninf;
        if (need_above) above += static_cast<unsigned>(v > logit);
        push_warp_top(v, idx);
      }
      if (need_above) {
        for (int o = 16; o > 0; o >>= 1) above += __shfl_xor_sync(kFullMask, above, o);
        if (lane == 0U) s.warp_finite[warp] = above;
      }
      __syncthreads();
      if (tid == 0U) {
        for (unsigned k = 0; k < count; ++k) {
          s.pair_logit[k] = s.scratch.warp_top.val[0][k];
          s.pair_id[k] = s.scratch.warp_top.id[0][k];
        }
        for (unsigned w = 1; w < static_cast<unsigned>(kSampleWarps); ++w) {
          for (unsigned k = 0; k < count; ++k) {
            const float cv = s.scratch.warp_top.val[w][k];
            const int ci = s.scratch.warp_top.id[w][k];
            if (!(cv > ninf)) break;
            const float tv = s.pair_logit[count - 1U];
            const int ti = s.pair_id[count - 1U];
            if (!(cv > tv || (cv == tv && ci < ti))) break;
            InsertSortedPair(s.pair_logit, s.pair_id, count, cv, ci);
          }
        }
        unsigned block_above = 0;
        if (need_above) {
          for (int i = 0; i < kSampleWarps; ++i) block_above += s.warp_finite[i];
        }
        s.rank_out = block_above;
      }
      if (kCluster > 1) {
        Blocks::Sync();
        if (rank == 0U && tid == 0U) {
          unsigned total_above = s.rank_out;
          for (unsigned r = 1; r < static_cast<unsigned>(kCluster); ++r) {
            total_above += *Blocks::At(&s.rank_out, r);
            const float* vals = Blocks::At(&s.pair_logit[0], r);
            const int* ids = Blocks::At(&s.pair_id[0], r);
            for (unsigned k = 0; k < count; ++k) {
              const float cv = vals[k];
              const int ci = ids[k];
              if (!(cv > ninf)) break;
              const float tv = s.pair_logit[count - 1U];
              const int ti = s.pair_id[count - 1U];
              if (!(cv > tv || (cv == tv && ci < ti))) break;
              InsertSortedPair(s.pair_logit, s.pair_id, count, cv, ci);
            }
          }
          s.rank_out = 1U + total_above;
        }
      } else if (tid == 0U) {
        s.rank_out = 1U + s.rank_out;
      }
    }
  } else if (tid == 0U && rank == 0U) {
    s.rank_out = 0U;
  }
  __syncthreads();
  if (rank == 0) {
    const double lse = s.lse;
    const unsigned final_rank = s.rank_out;
    const auto bits = static_cast<unsigned long long>(__double_as_longlong(lse));
    for (unsigned i = tid; i < static_cast<unsigned>(kSampleRecordWords); i += kSampleThreads) {
      std::int32_t word = 0;
      if (i == 0) word = token;
      if (i == 2) word = __float_as_int(static_cast<float>(static_cast<double>(logit) - lse));
      if (i == 3) word = __float_as_int(static_cast<float>(lse));
      if (i == 4) word = __float_as_int(logit);
      if (i == 5) word = static_cast<std::int32_t>(final_rank);
      if (i == 6) word = static_cast<std::int32_t>(top != 0 ? count : 0U);
      if (i == 8) word = static_cast<std::int32_t>(static_cast<std::uint32_t>(bits));
      if (i == 9) word = static_cast<std::int32_t>(static_cast<std::uint32_t>(bits >> 32U));
      if (i >= 10 && top != 0 && (i - 10) / 2 < count) {
        const unsigned j = (i - 10) / 2;
        word = (i % 2 == 0) ? s.pair_id[j] : __float_as_int(s.pair_logit[j]);
      }
      record[i] = word;
    }
  }
  // No block leaves while another may still read its shared memory.
  if (kCluster > 1) Blocks::Sync();
}

// A row a cluster of blocks (XM6) where the device runs clusters (compute
// capability 9.0 and later) and an 8-block one fits: the widest of 8, 4 or
// 2 blocks that keeps every block of the launch resident at once (rows
// times blocks within the SMs; a second wave would double the time), else
// a block a row. GB10, 248,320 logits, top-p 0.95 (ggml_ops_test's
// SampleRowsReportsItsTime): one row 0.69 ms a block, 0.16 ms a cluster
// of 8.
constexpr unsigned kSampleClusterMost = 8;

struct SampleDevice {
  bool clusters = false;
  unsigned sms = 0;
};

// The current device's facts, found once a device (up to kSampleDevices;
// past them every launch takes a block a row).
constexpr int kSampleDevices = 16;

SampleDevice FindSampleDevice(int device) {
  SampleDevice out{};
  int sms = 0;
  if (!::llmp::kernels::device::HasFeatures(device, execution::kClusters) ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return out;
  }
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kSampleClusterMost);
  config.blockDim = dim3(kSampleThreads);
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim.x = kSampleClusterMost;
  attribute.val.clusterDim.y = 1;
  attribute.val.clusterDim.z = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  int active = 0;
  // Neither query is a stream operation (safe under graph capture); a
  // refusal only means no clusters.
  const cudaError_t queried =
      cudaOccupancyMaxActiveClusters(&active, SampleRowsKernel<kSampleClusterMost>, &config);
  if (queried != cudaSuccess) (void)cudaGetLastError();  // this query's own error only
  out.clusters = queried == cudaSuccess && active > 0;
  out.sms = static_cast<unsigned>(sms);
  return out;
}

SampleDevice SampleDeviceInfo() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kSampleDevices) return {};
  static std::array<std::once_flag, kSampleDevices> once;
  static std::array<SampleDevice, kSampleDevices> info;
  std::call_once(once[static_cast<std::size_t>(device)],
                 [device] { info[static_cast<std::size_t>(device)] = FindSampleDevice(device); });
  return info[static_cast<std::size_t>(device)];
}

unsigned SampleClusterOf(unsigned rows) {
  const SampleDevice d = SampleDeviceInfo();
  if (!d.clusters) return 1;
  for (unsigned c = kSampleClusterMost; c > 1; c /= 2) {
    if (static_cast<unsigned long long>(rows) * c <= d.sms) return c;
  }
  return 1;
}

template <int kCluster>
void LaunchSampleCluster(cudaStream_t stream, unsigned rows, const float* logits, int n,
                         std::int64_t stride, const std::int32_t* params, std::int32_t* records) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(rows * kCluster);
  config.blockDim = dim3(kSampleThreads);
  config.stream = stream;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim.x = kCluster;
  attribute.val.clusterDim.y = 1;
  attribute.val.clusterDim.z = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  CUDA_CHECK(
      cudaLaunchKernelEx(&config, SampleRowsKernel<kCluster>, logits, n, stride, params, records));
}

}  // namespace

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
    switch (SampleClusterOf(count)) {
      case 8:
        LaunchSampleCluster<8>(context.stream(), count, logits, n, stride, rows, records);
        break;
      case 4:
        LaunchSampleCluster<4>(context.stream(), count, logits, n, stride, rows, records);
        break;
      case 2:
        LaunchSampleCluster<2>(context.stream(), count, logits, n, stride, rows, records);
        break;
      default:
        SampleRowsKernel<1>
            <<<count, kSampleThreads, 0, context.stream()>>>(logits, n, stride, rows, records);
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

// Compact 2-warp (BN=16) or 4-warp (BN=32/64) m16n8k16 BF16 MMA kernel for
// small-M (2..16), medium-N (512..16384) BF16 projections (such as hc_up
// [320, 10240]), beating legacy sm_80 WMMA cuBLASLt with zero memsets, zero
// atomics, STACK:0, 0 PDL hazards, and bit-deterministic accumulation.
template <int kBN, int kStages, bool kBf16Out>
__global__ void __launch_bounds__(kBN == 16 ? 64 : 128, (kBN == 64 && kStages >= 3) ? 3 : 4)
    Bf16CompactMmaKernel(const __nv_bfloat16* a, const __nv_bfloat16* b, void* d, int m, int n,
                         int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kWarps = (kBN == 16) ? 2 : 4;
  constexpr int kThreads = kWarps * 32;
  constexpr int kNTiles = kBN / (kWarps * 8);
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

  const int num_k_stages = k >> 6;  // k % 64 == 0
  if (num_k_stages <= 0) {
    return;
  }

  ggml_cuda_pdl_sync();

  constexpr int kRowsPerStep = kThreads / 8;  // 4 for 32T, 8 for 64T, 16 for 128T
  const int ar0 = tid >> 3;
  const int ac = tid & 7;

  auto issue_stage = [&](int ks, int buf) {
    const std::int64_t k_off = static_cast<std::int64_t>(ks) << 6;
#pragma unroll
    for (int i = 0; i < (16 / kRowsPerStep); ++i) {
      const int ar = (i * kRowsPerStep) + ar0;
      const int ac_swz = ac ^ (ar & 7);
      if (ar < m) {
        Mxfp8CpAsyncCg16(&smem_a[buf][ar][ac_swz],
                         a + (static_cast<std::int64_t>(ar) * k) + k_off + (ac << 3));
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
                         b + (static_cast<std::int64_t>(gn) * k) + k_off + (ac << 3));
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

  float acc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    acc[nt][0] = 0.0f;
    acc[nt][1] = 0.0f;
    acc[nt][2] = 0.0f;
    acc[nt][3] = 0.0f;
  }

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
    for (int kb = 0; kb < 4; ++kb) {
      const int c0 = (2 * kb) ^ g;
      const int c1 = ((2 * kb) + 1) ^ g;
      const std::uint32_t a0 = reinterpret_cast<const std::uint32_t*>(&smem_a[buf][g][c0])[l];
      const std::uint32_t a1 = reinterpret_cast<const std::uint32_t*>(&smem_a[buf][g + 8][c0])[l];
      const std::uint32_t a2 = reinterpret_cast<const std::uint32_t*>(&smem_a[buf][g][c1])[l];
      const std::uint32_t a3 = reinterpret_cast<const std::uint32_t*>(&smem_a[buf][g + 8][c1])[l];
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        const int br = (((warp * kNTiles) + nt) * 8) + g;
        const std::uint32_t b0 = reinterpret_cast<const std::uint32_t*>(&smem_b[buf][br][c0])[l];
        const std::uint32_t b1 = reinterpret_cast<const std::uint32_t*>(&smem_b[buf][br][c1])[l];
        MmaBf16M16N8K16(acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }

    __syncthreads();
  }

  const int r0 = g;
  const int r8 = g + 8;
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int col = n0 + (((warp * kNTiles) + nt) * 8) + (l * 2);
    if (col < n) {
      if constexpr (kBf16Out) {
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
          out[(static_cast<std::int64_t>(r0) * n) + col] = acc[nt][0];
          out[(static_cast<std::int64_t>(r0) * n) + col + 1] = acc[nt][1];
        }
        if (r8 < m) {
          out[(static_cast<std::int64_t>(r8) * n) + col] = acc[nt][2];
          out[(static_cast<std::int64_t>(r8) * n) + col + 1] = acc[nt][3];
        }
      }
    }
  }
  ggml_cuda_pdl_lc();
#else
  (void)a;
  (void)b;
  (void)d;
  (void)m;
  (void)n;
  (void)k;
#endif
}

}  // namespace

std::optional<std::expected<void, KernelFailure>> TryRunBf16CompactMma(LaunchContext& launch,
                                                                       ggml_tensor* node) {
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (device.cc < 800) {
    return std::nullopt;
  }
  const ggml_tensor* weights = node->src[0];
  const ggml_tensor* x = node->src[1];
  const int k = static_cast<int>(weights->ne[0]);
  const int n = static_cast<int>(weights->ne[1]);
  const int m = static_cast<int>(x->ne[1]);
  if (m < 2 || m > 16 || n < 512 || n > 16384 || (n % 2) != 0 || k < 64 || (k % 64) != 0) {
    return std::nullopt;
  }
  if ((reinterpret_cast<std::uintptr_t>(weights->data) & 15U) != 0U ||
      (reinterpret_cast<std::uintptr_t>(x->data) & 15U) != 0U) {
    return std::nullopt;
  }
  const bool bf16_out = node->type == GGML_TYPE_BF16;
  const int sms = device.nsm;
  return launch.Run(
      base::Bytes(0), [node, m, n, k, bf16_out, sms](ggml_backend_cuda_context& context) {
        const auto* a = static_cast<const __nv_bfloat16*>(node->src[1]->data);
        const auto* b = static_cast<const __nv_bfloat16*>(node->src[0]->data);
        void* d = node->data;
        cudaStream_t stream = context.stream();
        const bool use_bn64 = sms > 0 && ((n + 63) / 64) >= sms;
        const bool use_bn16 = !use_bn64 && sms > 0 && ((n + 31) / 32) < sms;
        const int bn = use_bn64 ? 64 : (use_bn16 ? 16 : 32);
        const unsigned threads = use_bn16 ? 64U : 128U;
        const dim3 grid(static_cast<unsigned>((n + bn - 1) / bn));
        const ggml_cuda_kernel_launch_params params(grid, dim3(threads), 0, stream);
        if (use_bn64) {
          if (bf16_out) {
            ggml_cuda_kernel_launch(Bf16CompactMmaKernel<64, 2, true>, params, a, b, d, m, n, k);
          } else {
            ggml_cuda_kernel_launch(Bf16CompactMmaKernel<64, 2, false>, params, a, b, d, m, n, k);
          }
        } else if (use_bn16) {
          if (bf16_out) {
            ggml_cuda_kernel_launch(Bf16CompactMmaKernel<16, 3, true>, params, a, b, d, m, n, k);
          } else {
            ggml_cuda_kernel_launch(Bf16CompactMmaKernel<16, 3, false>, params, a, b, d, m, n, k);
          }
        } else {
          if (bf16_out) {
            ggml_cuda_kernel_launch(Bf16CompactMmaKernel<32, 3, true>, params, a, b, d, m, n, k);
          } else {
            ggml_cuda_kernel_launch(Bf16CompactMmaKernel<32, 3, false>, params, a, b, d, m, n, k);
          }
        }
      });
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

// Zero-local-memory slot writer: up to 7 replacement pointers passed as scalar
// kernel arguments (constant memory, no stack/local array spill). Each block
// handles one (slot, row) pair and loops over w4 with 256 threads. Plain input
// pointers (no __restrict__) keep RE-069 PDL safety clean.
__global__ void __launch_bounds__(256)
    WriteSlotsVec4Kernel2D(const float4* r, float4* __restrict__ out, int w4, int streams,
                           int count, int s0, const float4* v0, int s1, const float4* v1, int s2,
                           const float4* v2, int s3, const float4* v3, int s4, const float4* v4,
                           int s5, const float4* v5, int s6, const float4* v6) {
  ggml_cuda_pdl_lc();
  const int s = static_cast<int>(blockIdx.x);
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.y);
  const float4* src = nullptr;
  if (count > 0 && s == s0) src = v0;
  if (count > 1 && s == s1) src = v1;
  if (count > 2 && s == s2) src = v2;
  if (count > 3 && s == s3) src = v3;
  if (count > 4 && s == s4) src = v4;
  if (count > 5 && s == s5) src = v5;
  if (count > 6 && s == s6) src = v6;
  const std::int64_t dst_base = ((row * streams) + s) * w4;
  const float4* in_row = src != nullptr ? (src + (row * w4)) : (r + dst_base);
  float4* out_row = out + dst_base;
  ggml_cuda_pdl_sync();
  for (int c = static_cast<int>(threadIdx.x); c < w4; c += 256) {
    out_row[c] = in_row[c];
  }
}

__global__ void __launch_bounds__(256)
    WriteSlotsScalarKernel2D(const float* r, float* __restrict__ out, int w, int streams, int count,
                             int s0, const float* v0, int s1, const float* v1, int s2,
                             const float* v2, int s3, const float* v3, int s4, const float* v4,
                             int s5, const float* v5, int s6, const float* v6) {
  ggml_cuda_pdl_lc();
  const int s = static_cast<int>(blockIdx.x);
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.y);
  const float* src = nullptr;
  if (count > 0 && s == s0) src = v0;
  if (count > 1 && s == s1) src = v1;
  if (count > 2 && s == s2) src = v2;
  if (count > 3 && s == s3) src = v3;
  if (count > 4 && s == s4) src = v4;
  if (count > 5 && s == s5) src = v5;
  if (count > 6 && s == s6) src = v6;
  const std::int64_t dst_base = ((row * streams) + s) * w;
  const float* in_row = src != nullptr ? (src + (row * w)) : (r + dst_base);
  float* out_row = out + dst_base;
  ggml_cuda_pdl_sync();
  for (int c = static_cast<int>(threadIdx.x); c < w; c += 256) {
    out_row[c] = in_row[c];
  }
}

__global__ void __launch_bounds__(256)
    WriteSlotsInPlaceVec4Kernel2D(float4* __restrict__ out, int w4, int streams, int s0,
                                  const float4* v0, int s1, const float4* v1, int s2,
                                  const float4* v2, int s3, const float4* v3, int s4,
                                  const float4* v4, int s5, const float4* v5, int s6,
                                  const float4* v6) {
  ggml_cuda_pdl_lc();
  const int k = static_cast<int>(blockIdx.x);
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.y);
  int s = s0;
  const float4* src = v0;
  if (k == 1) {
    s = s1;
    src = v1;
  } else if (k == 2) {
    s = s2;
    src = v2;
  } else if (k == 3) {
    s = s3;
    src = v3;
  } else if (k == 4) {
    s = s4;
    src = v4;
  } else if (k == 5) {
    s = s5;
    src = v5;
  } else if (k == 6) {
    s = s6;
    src = v6;
  }
  const float4* in_row = src + (row * w4);
  float4* out_row = out + ((row * streams) + s) * w4;
  ggml_cuda_pdl_sync();
  for (int c = static_cast<int>(threadIdx.x); c < w4; c += 256) {
    out_row[c] = in_row[c];
  }
}

__global__ void __launch_bounds__(256)
    WriteSlotsInPlaceScalarKernel2D(float* __restrict__ out, int w, int streams, int s0,
                                    const float* v0, int s1, const float* v1, int s2,
                                    const float* v2, int s3, const float* v3, int s4,
                                    const float* v4, int s5, const float* v5, int s6,
                                    const float* v6) {
  ggml_cuda_pdl_lc();
  const int k = static_cast<int>(blockIdx.x);
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.y);
  int s = s0;
  const float* src = v0;
  if (k == 1) {
    s = s1;
    src = v1;
  } else if (k == 2) {
    s = s2;
    src = v2;
  } else if (k == 3) {
    s = s3;
    src = v3;
  } else if (k == 4) {
    s = s4;
    src = v4;
  } else if (k == 5) {
    s = s5;
    src = v5;
  } else if (k == 6) {
    s = s6;
    src = v6;
  }
  const float* in_row = src + (row * w);
  float* out_row = out + ((row * streams) + s) * w;
  ggml_cuda_pdl_sync();
  for (int c = static_cast<int>(threadIdx.x); c < w; c += 256) {
    out_row[c] = in_row[c];
  }
}

// Fast 256-thread single-pass register-cached PDL DualRmsNormConcat for
// 16-byte-aligned F32 rows of width <= 4096 (1 <= kVpt <= 4). Launched with
// grid = dim3(rows, 2) so sides `a` (blockIdx.y == 0) and `b` (blockIdx.y == 1)
// execute in parallel across 2 SMs with half the register/SMEM footprint, a
// single __syncthreads(), and early PDL launch completion; bit-identical to
// DualRmsNormConcatKernel.
template <bool kBf16Out, int kVpt>
__global__ void __launch_bounds__(256, 2)
    BlockMixDualRmsNormConcatKernel(const float* entries, const float* queries,
                                    const float* partial, const float* x_in,
                                    float* __restrict__ mix_out, void* __restrict__ norm_out, int w,
                                    int n_entries, int total_n, std::int64_t e_s1,
                                    std::int64_t e_s2, float mix_eps, float dual_eps,
                                    bool use_smem) {
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  extern __shared__ float4 sh_e4[];
  __shared__ BlockMixStaticSmem st;
  auto& warp_ss = st.warp_ss;
  auto& warp_dot = st.warp_dot;
  auto& w_eff = st.w_eff;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const std::int64_t r = blockIdx.x;
  const float inv_w = 1.0f / static_cast<float>(w);
  const float inv_sqrt_w = rsqrtf(static_cast<float>(w));
  const float* row_entries = entries + r * e_s2;
  const float* row_partial = partial != nullptr ? partial + r * w : nullptr;
  const float* row_x = x_in + r * w;
  float* row_mix = mix_out + r * w;

  if constexpr (kVpt > 0) {
    const int w4 = w >> 2;
    const std::int64_t e_s1_4 = e_s1 >> 2;
    const auto* row_e4 = reinterpret_cast<const float4*>(row_entries);
    const auto* row_p4 = reinterpret_cast<const float4*>(row_partial);
    const auto* q4 = reinterpret_cast<const float4*>(queries);
    const auto* rx4 = reinterpret_cast<const float4*>(row_x);
    auto* rm4 = reinterpret_cast<float4*>(row_mix);

    float4 q_reg[kVpt];
#pragma unroll
    for (int it = 0; it < kVpt; ++it) {
      const int c = tid + (it * 256);
      if (c < w4) q_reg[it] = q4[c];
    }

    for (int i = 0; i < total_n; ++i) {
      const float4* ei = i < n_entries ? row_e4 + static_cast<std::int64_t>(i) * e_s1_4 : row_p4;
      float4* sh_i = use_smem ? sh_e4 + static_cast<std::int64_t>(i) * w4 : nullptr;
      float ss = 0.0f;
      float dot0 = 0.0f;
#pragma unroll
      for (int it = 0; it < kVpt; ++it) {
        const int c = tid + (it * 256);
        if (c < w4) {
          const float4 ev = ei[c];
          if (use_smem) sh_i[c] = ev;
          ss = BlockMixDot4(ss, ev, ev);
          dot0 = BlockMixDot4(dot0, ev, q_reg[it]);
        }
      }
      ss = WarpSum32(ss);
      if (lane == 0) warp_ss[warp][i] = ss;
      const float d = WarpSum32(dot0);
      if (lane == 0) warp_dot[warp][0][i] = d;
    }
    __syncthreads();

    if (warp == 0) {
      float inv_rms_lane = 0.0f;
      if (lane < total_n) {
        float total_ss = 0.0f;
#pragma unroll
        for (int wp = 0; wp < 8; ++wp) total_ss += warp_ss[wp][lane];
        inv_rms_lane = rsqrtf(total_ss * inv_w + mix_eps);
      }
      float sc = -INFINITY;
      if (lane < total_n) {
        float total_dot = 0.0f;
#pragma unroll
        for (int wp = 0; wp < 8; ++wp) total_dot += warp_dot[wp][0][lane];
        sc = (total_dot * inv_rms_lane) * inv_sqrt_w;
      }
      float mx = sc;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
      const float ex = lane < total_n ? expf(sc - mx) : 0.0f;
      float sum = ex;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
      if (lane < total_n) {
        w_eff[0][lane] = (ex / sum) * inv_rms_lane;
      }
    }
    __syncthreads();

    float4 m_reg[kVpt];
    float4 x_reg[kVpt];
    float m_ss = 0.0f;
    float x_ss = 0.0f;
#pragma unroll
    for (int it = 0; it < kVpt; ++it) {
      const int c = tid + (it * 256);
      if (c < w4) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = 0; i < total_n; ++i) {
          const float4 ev =
              use_smem
                  ? sh_e4[static_cast<std::int64_t>(i) * w4 + c]
                  : (i < n_entries ? row_e4[static_cast<std::int64_t>(i) * e_s1_4 + c] : row_p4[c]);
          BlockMixFma4(acc, w_eff[0][i], ev);
        }
        rm4[c] = acc;
        m_reg[it] = acc;
        m_ss += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;

        const float4 xv = rx4[c];
        x_reg[it] = xv;
        x_ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
      }
    }
    x_ss = WarpSum32(x_ss);
    m_ss = WarpSum32(m_ss);
    if (lane == 0) {
      warp_ss[warp][0] = x_ss;
      warp_ss[warp][1] = m_ss;
    }
    __syncthreads();

    float total_x = 0.0f;
    float total_m = 0.0f;
#pragma unroll
    for (int wp = 0; wp < 8; ++wp) {
      total_x += warp_ss[wp][0];
      total_m += warp_ss[wp][1];
    }
    const float inv_x = rsqrtf(total_x * inv_w + dual_eps);
    const float inv_m = rsqrtf(total_m * inv_w + dual_eps);

    if constexpr (kBf16Out) {
      auto* ro_x = reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(norm_out) + (r * (2 * w)));
      auto* ro_m =
          reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(norm_out) + (r * (2 * w)) + w);
#pragma unroll
      for (int it = 0; it < kVpt; ++it) {
        const int c = tid + (it * 256);
        if (c < w4) {
          const float4 xv = x_reg[it];
          const float4 mv = m_reg[it];
          ro_x[c] = PackBf16x4(xv.x * inv_x, xv.y * inv_x, xv.z * inv_x, xv.w * inv_x);
          ro_m[c] = PackBf16x4(mv.x * inv_m, mv.y * inv_m, mv.z * inv_m, mv.w * inv_m);
        }
      }
    } else {
      auto* ro_x = reinterpret_cast<float4*>(static_cast<float*>(norm_out) + (r * (2 * w)));
      auto* ro_m = reinterpret_cast<float4*>(static_cast<float*>(norm_out) + (r * (2 * w)) + w);
#pragma unroll
      for (int it = 0; it < kVpt; ++it) {
        const int c = tid + (it * 256);
        if (c < w4) {
          const float4 xv = x_reg[it];
          const float4 mv = m_reg[it];
          ro_x[c] = make_float4(xv.x * inv_x, xv.y * inv_x, xv.z * inv_x, xv.w * inv_x);
          ro_m[c] = make_float4(mv.x * inv_m, mv.y * inv_m, mv.z * inv_m, mv.w * inv_m);
        }
      }
    }
  } else {
    // Generic scalar/large-W fallback (kVpt == 0).
    for (int i = 0; i < total_n; ++i) {
      const float* ei =
          i < n_entries ? row_entries + static_cast<std::int64_t>(i) * e_s1 : row_partial;
      float ss = 0.0f;
      float dot0 = 0.0f;
      for (std::int64_t c = tid; c < w; c += 256) {
        const float ev = ei[c];
        ss += ev * ev;
        dot0 += ev * queries[c];
      }
      ss = WarpSum32(ss);
      if (lane == 0) warp_ss[warp][i] = ss;
      const float d = WarpSum32(dot0);
      if (lane == 0) warp_dot[warp][0][i] = d;
    }
    __syncthreads();

    if (warp == 0) {
      float inv_rms_lane = 0.0f;
      if (lane < total_n) {
        float total_ss = 0.0f;
#pragma unroll
        for (int wp = 0; wp < 8; ++wp) total_ss += warp_ss[wp][lane];
        inv_rms_lane = rsqrtf(total_ss * inv_w + mix_eps);
      }
      float sc = -INFINITY;
      if (lane < total_n) {
        float total_dot = 0.0f;
#pragma unroll
        for (int wp = 0; wp < 8; ++wp) total_dot += warp_dot[wp][0][lane];
        sc = (total_dot * inv_rms_lane) * inv_sqrt_w;
      }
      float mx = sc;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
      const float ex = lane < total_n ? expf(sc - mx) : 0.0f;
      float sum = ex;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 16);
      if (lane < total_n) {
        w_eff[0][lane] = (ex / sum) * inv_rms_lane;
      }
    }
    __syncthreads();

    float x_ss = 0.0f;
    float m_ss = 0.0f;
    for (std::int64_t c = tid; c < w; c += 256) {
      float acc = 0.0f;
      for (int i = 0; i < total_n; ++i) {
        const float ev =
            i < n_entries ? row_entries[static_cast<std::int64_t>(i) * e_s1 + c] : row_partial[c];
        acc += w_eff[0][i] * ev;
      }
      row_mix[c] = acc;
      m_ss += acc * acc;
      const float xv = row_x[c];
      x_ss += xv * xv;
    }
    x_ss = WarpSum32(x_ss);
    m_ss = WarpSum32(m_ss);
    if (lane == 0) {
      warp_ss[warp][0] = x_ss;
      warp_ss[warp][1] = m_ss;
    }
    __syncthreads();

    float total_x = 0.0f;
    float total_m = 0.0f;
#pragma unroll
    for (int wp = 0; wp < 8; ++wp) {
      total_x += warp_ss[wp][0];
      total_m += warp_ss[wp][1];
    }
    const float inv_x = rsqrtf(total_x * inv_w + dual_eps);
    const float inv_m = rsqrtf(total_m * inv_w + dual_eps);
    for (std::int64_t c = tid; c < w; c += 256) {
      const float vx = row_x[c] * inv_x;
      const float vm = row_mix[c] * inv_m;
      if constexpr (kBf16Out) {
        auto* ro = static_cast<__nv_bfloat16*>(norm_out) + (r * (2 * w));
        ro[c] = __float2bfloat16_rn(vx);
        ro[w + c] = __float2bfloat16_rn(vm);
      } else {
        auto* ro = static_cast<float*>(norm_out) + (r * (2 * w));
        ro[c] = vx;
        ro[w + c] = vm;
      }
    }
  }
}

template <bool kBf16Out, int kVpt>
__global__ void __launch_bounds__(256)
    DualRmsNormConcatVec256Kernel(const float* a, const float* b, void* __restrict__ out, int w,
                                  float eps) {
  ggml_cuda_pdl_lc();
  __shared__ float warp_s[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const std::int64_t r = blockIdx.x;
  const int side = static_cast<int>(blockIdx.y);
  const int w4 = w >> 2;
  const auto* src4 = reinterpret_cast<const float4*>((side == 0 ? a : b) + (r * w));

  ggml_cuda_pdl_sync();

  float4 x_reg[kVpt];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < kVpt; ++i) {
    const int c = tid + (i * 256);
    if (c < w4) {
      const float4 x = src4[c];
      x_reg[i] = x;
      ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }
  }
  ss = WarpSum32(ss);
  if (lane == 0) {
    warp_s[warp] = ss;
  }
  __syncthreads();

  float total = 0.0f;
#pragma unroll
  for (int wp = 0; wp < 8; ++wp) {
    total += warp_s[wp];
  }
  const float inv = rsqrtf(total * (1.0f / static_cast<float>(w)) + eps);

  if constexpr (kBf16Out) {
    auto* ro2 =
        reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + (r * (2 * w)) + (side * w));
#pragma unroll
    for (int i = 0; i < kVpt; ++i) {
      const int c = tid + (i * 256);
      if (c < w4) {
        const float4 x = x_reg[i];
        ro2[c] = PackBf16x4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
      }
    }
  } else {
    auto* ro4 = reinterpret_cast<float4*>(static_cast<float*>(out) + (r * (2 * w)) + (side * w));
#pragma unroll
    for (int i = 0; i < kVpt; ++i) {
      const int c = tid + (i * 256);
      if (c < w4) {
        const float4 x = x_reg[i];
        ro4[c] = make_float4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
      }
    }
  }
}

template <bool kBf16Out>
__global__ void __launch_bounds__(256)
    DualRmsNormConcatKernel(const float* a, const float* b, void* __restrict__ out, int w,
                            float eps) {
  ggml_cuda_pdl_lc();
  __shared__ float warp_s[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const std::int64_t r = blockIdx.x;
  const int side = static_cast<int>(blockIdx.y);
  const float* rs = (side == 0 ? a : b) + (r * w);
  const bool vec4 = ((w & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(rs) & 15U) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(out) & (kBf16Out ? 7U : 15U)) == 0);
  const int w4 = w >> 2;

  ggml_cuda_pdl_sync();

  float ss = 0.0f;
  if (vec4) {
    const auto* rs4 = reinterpret_cast<const float4*>(rs);
    for (int c = tid; c < w4; c += 256) {
      const float4 x = rs4[c];
      ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }
  } else {
    for (int c = tid; c < w; c += 256) {
      const float x = rs[c];
      ss += x * x;
    }
  }
  ss = WarpSum32(ss);
  if (lane == 0) {
    warp_s[warp] = ss;
  }
  __syncthreads();

  float total = 0.0f;
#pragma unroll
  for (int wp = 0; wp < 8; ++wp) {
    total += warp_s[wp];
  }
  const float inv = rsqrtf(total * (1.0f / static_cast<float>(w)) + eps);

  if (vec4) {
    const auto* rs4 = reinterpret_cast<const float4*>(rs);
    if constexpr (kBf16Out) {
      auto* ro2 =
          reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + (r * (2 * w)) + (side * w));
      for (int c = tid; c < w4; c += 256) {
        const float4 x = rs4[c];
        ro2[c] = PackBf16x4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
      }
    } else {
      auto* ro4 = reinterpret_cast<float4*>(static_cast<float*>(out) + (r * (2 * w)) + (side * w));
      for (int c = tid; c < w4; c += 256) {
        const float4 x = rs4[c];
        ro4[c] = make_float4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
      }
    }
  } else {
    if constexpr (kBf16Out) {
      auto* ro = static_cast<__nv_bfloat16*>(out) + (r * (2 * w)) + (side * w);
      for (int c = tid; c < w; c += 256) {
        ro[c] = __float2bfloat16_rn(rs[c] * inv);
      }
    } else {
      auto* ro = static_cast<float*>(out) + (r * (2 * w)) + (side * w);
      for (int c = tid; c < w; c += 256) {
        ro[c] = rs[c] * inv;
      }
    }
  }
}

__global__ void __launch_bounds__(256)
    TanhGateMixVec4Kernel(const float4* x, const float4* m, const float4* f, const float4* g,
                          float4* __restrict__ out, std::int64_t n4) {
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n4) {
    return;
  }
  const float4 xv = x[i];
  const float4 mv = m[i];
  const float4 fv = f[i];
  const float4 gv = g[i];
  out[i] = make_float4((xv.x - tanhf(fv.x) * xv.x) + tanhf(gv.x) * mv.x,
                       (xv.y - tanhf(fv.y) * xv.y) + tanhf(gv.y) * mv.y,
                       (xv.z - tanhf(fv.z) * xv.z) + tanhf(gv.z) * mv.z,
                       (xv.w - tanhf(fv.w) * xv.w) + tanhf(gv.w) * mv.w);
}

__global__ void __launch_bounds__(256)
    TanhGateMixScalarKernel(const float* x, const float* m, const float* f, const float* g,
                            float* __restrict__ out, std::int64_t n) {
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float xv = x[i];
  const float mv = m[i];
  const float fv = f[i];
  const float gv = g[i];
  out[i] = (xv - tanhf(fv) * xv) + tanhf(gv) * mv;
}

__device__ __forceinline__ uint4 LoadNoAllocEvictFirst128(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
  std::uint64_t policy = 0ULL;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
  uint4 out;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
      : "l"(ptr), "l"(policy));
  return out;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 out;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
               : "l"(ptr));
  return out;
#else
  return __ldg(ptr);
#endif
}

template <typename WeightT, int kRows>
__global__ void __launch_bounds__(256)
    DualGateProjTanhMixK64Kernel(const float* x, const float* m, const float* down,
                                 const WeightT* forget_w, const WeightT* gain_w,
                                 float* __restrict__ out, int width) {
  ggml_cuda_pdl_lc();
  const int tid = static_cast<int>(threadIdx.x);
  const int row = (static_cast<int>(blockIdx.x) * 32) + (tid >> 3);
  const int lane = tid & 7;
  const bool active = row < width;
  const int safe_row = active ? row : (width - 1);
  const std::int64_t row_off = static_cast<std::int64_t>(safe_row) * 64;
  const auto* fw8 = reinterpret_cast<const uint4*>(forget_w + row_off);
  const auto* gw8 = reinterpret_cast<const uint4*>(gain_w + row_off);

  // Overlap static weight L2 prefetch with the preceding kernel before PDL sync
  // without issuing LDG before ACQBULK (RE-069 / pdl_audit.py).
  if (active && lane == 0) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(fw8));
    asm volatile("prefetch.global.L2 [%0];" ::"l"(gw8));
  }

  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");

  uint4 fu = make_uint4(0U, 0U, 0U, 0U);
  uint4 gu = make_uint4(0U, 0U, 0U, 0U);
  if (active) {
    fu = LoadNoAllocEvictFirst128(fw8 + lane);
    gu = LoadNoAllocEvictFirst128(gw8 + lane);
  }

  float f_sum[kRows];
  float g_sum[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    f_sum[r] = 0.0f;
    g_sum[r] = 0.0f;
  }

  if (active) {
    const auto unpack = [](unsigned int bits, float& lo, float& hi) {
      if constexpr (std::is_same_v<WeightT, nv_bfloat16>) {
        const nv_bfloat162 v = *reinterpret_cast<const nv_bfloat162*>(&bits);
        const float2 f2 = __bfloat1622float2(v);
        lo = f2.x;
        hi = f2.y;
      } else {
        const half2 v = *reinterpret_cast<const half2*>(&bits);
        const float2 f2 = __half22float2(v);
        lo = f2.x;
        hi = f2.y;
      }
    };
    float f0, f1, f2, f3, f4, f5, f6, f7;
    float g0, g1, g2, g3, g4, g5, g6, g7;
    unpack(fu.x, f0, f1);
    unpack(fu.y, f2, f3);
    unpack(fu.z, f4, f5);
    unpack(fu.w, f6, f7);
    unpack(gu.x, g0, g1);
    unpack(gu.y, g2, g3);
    unpack(gu.z, g4, g5);
    unpack(gu.w, g6, g7);
    const int base = lane << 3;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const float4 d0 = *reinterpret_cast<const float4*>(down + (r * 64) + base);
      const float4 d1 = *reinterpret_cast<const float4*>(down + (r * 64) + base + 4);
      f_sum[r] = fmaf(f0, d0.x, fmaf(f1, d0.y, fmaf(f2, d0.z, fmaf(f3, d0.w, f_sum[r]))));
      f_sum[r] = fmaf(f4, d1.x, fmaf(f5, d1.y, fmaf(f6, d1.z, fmaf(f7, d1.w, f_sum[r]))));
      g_sum[r] = fmaf(g0, d0.x, fmaf(g1, d0.y, fmaf(g2, d0.z, fmaf(g3, d0.w, g_sum[r]))));
      g_sum[r] = fmaf(g4, d1.x, fmaf(g5, d1.y, fmaf(g6, d1.z, fmaf(g7, d1.w, g_sum[r]))));
    }
  }

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    float fv = f_sum[r];
    float gv = g_sum[r];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      fv += __shfl_xor_sync(0xffffffffU, fv, off);
      gv += __shfl_xor_sync(0xffffffffU, gv, off);
    }
    if (active && lane == 0) {
      const std::int64_t idx = (static_cast<std::int64_t>(r) * width) + row;
      const float xv = x[idx];
      const float mv = m[idx];
      out[idx] = (xv - tanhf(fv) * xv) + tanhf(gv) * mv;
    }
  }
}

template <typename WeightT, int kRows>
__global__ void __launch_bounds__(256)
    DualGateProjTanhMixKernel(const float* x, const float* m, const float* down,
                              const WeightT* forget_w, const WeightT* gain_w,
                              float* __restrict__ out, int width, int k) {
  ggml_cuda_pdl_lc();
  extern __shared__ float s_down[];
  const int tid = static_cast<int>(threadIdx.x);
  const int row = (static_cast<int>(blockIdx.x) * 32) + (tid >> 3);
  const int lane = tid & 7;
  const bool active = row < width;
  const int safe_row = active ? row : (width - 1);
  const std::int64_t row_off = static_cast<std::int64_t>(safe_row) * k;

#if __CUDA_ARCH__ >= 900
  if (active) {
    if constexpr (std::is_same_v<WeightT, float>) {
      if ((lane * 4) < k) {
        asm volatile("prefetch.global.L2 [%0];" : : "l"(forget_w + row_off + (lane * 4)));
        asm volatile("prefetch.global.L2 [%0];" : : "l"(gain_w + row_off + (lane * 4)));
      }
    } else {
      if ((lane * 8) < k) {
        asm volatile("prefetch.global.L2 [%0];" : : "l"(forget_w + row_off + (lane * 8)));
        asm volatile("prefetch.global.L2 [%0];" : : "l"(gain_w + row_off + (lane * 8)));
      }
    }
  }
#endif

  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");

  const int total_down = kRows * k;
  for (int i = tid; i < total_down; i += 256) {
    s_down[i] = down[i];
  }
  __syncthreads();

  float f_sum[kRows];
  float g_sum[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    f_sum[r] = 0.0f;
    g_sum[r] = 0.0f;
  }

  if (active) {
    if constexpr (std::is_same_v<WeightT, float>) {
      const auto* fw4 = reinterpret_cast<const float4*>(forget_w + row_off);
      const auto* gw4 = reinterpret_cast<const float4*>(gain_w + row_off);
      const int k4 = k >> 2;
      for (int c4 = lane; c4 < k4; c4 += 8) {
        const float4 fv = fw4[c4];
        const float4 gv = gw4[c4];
        const int base = c4 << 2;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const float4 dv = *reinterpret_cast<const float4*>(s_down + (r * k) + base);
          f_sum[r] =
              fmaf(fv.x, dv.x, fmaf(fv.y, dv.y, fmaf(fv.z, dv.z, fmaf(fv.w, dv.w, f_sum[r]))));
          g_sum[r] =
              fmaf(gv.x, dv.x, fmaf(gv.y, dv.y, fmaf(gv.z, dv.z, fmaf(gv.w, dv.w, g_sum[r]))));
        }
      }
    } else {
      const auto* fw8 = reinterpret_cast<const uint4*>(forget_w + row_off);
      const auto* gw8 = reinterpret_cast<const uint4*>(gain_w + row_off);
      const int k8 = k >> 3;
      const auto unpack = [](unsigned int bits, float& lo, float& hi) {
        if constexpr (std::is_same_v<WeightT, nv_bfloat16>) {
          const nv_bfloat162 v = *reinterpret_cast<const nv_bfloat162*>(&bits);
          const float2 f2 = __bfloat1622float2(v);
          lo = f2.x;
          hi = f2.y;
        } else {
          const half2 v = *reinterpret_cast<const half2*>(&bits);
          const float2 f2 = __half22float2(v);
          lo = f2.x;
          hi = f2.y;
        }
      };
      for (int c8 = lane; c8 < k8; c8 += 8) {
        const uint4 fu = fw8[c8];
        const uint4 gu = gw8[c8];
        const int base = c8 << 3;
        float f0, f1, f2, f3, f4, f5, f6, f7;
        float g0, g1, g2, g3, g4, g5, g6, g7;
        unpack(fu.x, f0, f1);
        unpack(fu.y, f2, f3);
        unpack(fu.z, f4, f5);
        unpack(fu.w, f6, f7);
        unpack(gu.x, g0, g1);
        unpack(gu.y, g2, g3);
        unpack(gu.z, g4, g5);
        unpack(gu.w, g6, g7);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const float4 d0 = *reinterpret_cast<const float4*>(s_down + (r * k) + base);
          const float4 d1 = *reinterpret_cast<const float4*>(s_down + (r * k) + base + 4);
          f_sum[r] = fmaf(f0, d0.x, fmaf(f1, d0.y, fmaf(f2, d0.z, fmaf(f3, d0.w, f_sum[r]))));
          f_sum[r] = fmaf(f4, d1.x, fmaf(f5, d1.y, fmaf(f6, d1.z, fmaf(f7, d1.w, f_sum[r]))));
          g_sum[r] = fmaf(g0, d0.x, fmaf(g1, d0.y, fmaf(g2, d0.z, fmaf(g3, d0.w, g_sum[r]))));
          g_sum[r] = fmaf(g4, d1.x, fmaf(g5, d1.y, fmaf(g6, d1.z, fmaf(g7, d1.w, g_sum[r]))));
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    float fv = f_sum[r];
    float gv = g_sum[r];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      fv += __shfl_xor_sync(0xffffffffU, fv, off);
      gv += __shfl_xor_sync(0xffffffffU, gv, off);
    }
    if (active && lane == 0) {
      const std::int64_t idx = (static_cast<std::int64_t>(r) * width) + row;
      const float xv = x[idx];
      const float mv = m[idx];
      out[idx] = (xv - tanhf(fv) * xv) + tanhf(gv) * mv;
    }
  }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ std::uint32_t DualGateSmem32(const void* p) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void DualGateLdsm4(std::uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(DualGateSmem32(p)));
}

__device__ __forceinline__ void DualGateMma16x8x16Bf16(float (&c)[4], const std::uint32_t (&a)[4],
                                                       std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void DualGateSplitTripleBf16(float x0, float x1, std::uint32_t& hi,
                                                        std::uint32_t& mid, std::uint32_t& lo) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
  const float2 hf = __bfloat1622float2(h);
  const float r0 = x0 - hf.x;
  const float r1 = x1 - hf.y;
  const __nv_bfloat162 m = __floats2bfloat162_rn(r0, r1);
  const float2 mf = __bfloat1622float2(m);
  const __nv_bfloat162 l = __floats2bfloat162_rn(r0 - mf.x, r1 - mf.y);
  std::memcpy(&hi, &h, sizeof(hi));
  std::memcpy(&mid, &m, sizeof(mid));
  std::memcpy(&lo, &l, sizeof(lo));
}
#endif

// Tensor Core MMA prefill kernel (rows > 4, BF16 weights only, k % 16 == 0) for
// DualGateProjTanhMix: 64x64 tile, BK=32, 3-term (hi+mid+lo) BF16 split of F32
// `down` (full 24-bit mantissa accuracy against exact BF16 weights, no F16
// overflow) plus exact IEEE tanhf epilogue.
__global__ void __launch_bounds__(256, 2)
    DualGateProjTanhMixMmaKernel(const float* x, const float* m, const float* down,
                                 const nv_bfloat16* forget_w, const nv_bfloat16* gain_w,
                                 float* __restrict__ out, int width, int rows, int k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");

  constexpr int kBk = 32;
  constexpr int kSmemStride = kBk + 8;  // 40 elements = 80 bytes (16B aligned, bank-conflict free)
  __shared__ nv_bfloat16 s_down_hi[64][kSmemStride];
  __shared__ nv_bfloat16 s_down_mid[64][kSmemStride];
  __shared__ nv_bfloat16 s_down_lo[64][kSmemStride];
  __shared__ nv_bfloat16 s_fw[64][kSmemStride];
  __shared__ nv_bfloat16 s_gw[64][kSmemStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;  // 0..3 -> 16 rows each
  const int warp_n = warp & 1;   // 0..1 -> 32 cols each
  const int w_base = static_cast<int>(blockIdx.x) * 64;
  const int r_base = static_cast<int>(blockIdx.y) * 64;

  const int load_row = tid >> 2;      // 0..63
  const int load_c = (tid & 3) << 3;  // 0, 8, 16, 24

  float f_acc[4][4];
  float g_acc[4][4];
#pragma unroll
  for (int n = 0; n < 4; ++n) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      f_acc[n][j] = 0.0f;
      g_acc[n][j] = 0.0f;
    }
  }

  const int a_row = lane & 15;
  const int a_col = (lane >> 4) << 3;
  const int b_row = ((lane >> 4) << 3) + (lane & 7);
  const int b_col = ((lane >> 3) & 1) << 3;

  for (int k0 = 0; k0 < k; k0 += kBk) {
    const int c_abs = k0 + load_c;
    const bool c_in = c_abs < k;  // k % 16 == 0 guarantees c_abs + 7 < k when c_in

    const int r = r_base + load_row;
    uint4 d_hi = make_uint4(0U, 0U, 0U, 0U);
    uint4 d_mid = make_uint4(0U, 0U, 0U, 0U);
    uint4 d_lo = make_uint4(0U, 0U, 0U, 0U);
    if (r < rows && c_in) {
      const float* dp = down + (static_cast<std::int64_t>(r) * k) + c_abs;
      const float4 dv0 = *reinterpret_cast<const float4*>(dp);
      const float4 dv1 = *reinterpret_cast<const float4*>(dp + 4);
      DualGateSplitTripleBf16(dv0.x, dv0.y, d_hi.x, d_mid.x, d_lo.x);
      DualGateSplitTripleBf16(dv0.z, dv0.w, d_hi.y, d_mid.y, d_lo.y);
      DualGateSplitTripleBf16(dv1.x, dv1.y, d_hi.z, d_mid.z, d_lo.z);
      DualGateSplitTripleBf16(dv1.z, dv1.w, d_hi.w, d_mid.w, d_lo.w);
    }
    *reinterpret_cast<uint4*>(&s_down_hi[load_row][load_c]) = d_hi;
    *reinterpret_cast<uint4*>(&s_down_mid[load_row][load_c]) = d_mid;
    *reinterpret_cast<uint4*>(&s_down_lo[load_row][load_c]) = d_lo;

    const int w = w_base + load_row;
    uint4 fw_v = make_uint4(0U, 0U, 0U, 0U);
    uint4 gw_v = make_uint4(0U, 0U, 0U, 0U);
    if (w < width && c_in) {
      const std::int64_t w_off = (static_cast<std::int64_t>(w) * k) + c_abs;
      fw_v = *reinterpret_cast<const uint4*>(forget_w + w_off);
      gw_v = *reinterpret_cast<const uint4*>(gain_w + w_off);
    }
    *reinterpret_cast<uint4*>(&s_fw[load_row][load_c]) = fw_v;
    *reinterpret_cast<uint4*>(&s_gw[load_row][load_c]) = gw_v;

    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < kBk; kk += 16) {
      std::uint32_t a_hi[4];
      std::uint32_t a_mid[4];
      std::uint32_t a_lo[4];
      DualGateLdsm4(a_hi, &s_down_hi[(warp_m * 16) + a_row][kk + a_col]);
      DualGateLdsm4(a_mid, &s_down_mid[(warp_m * 16) + a_row][kk + a_col]);
      DualGateLdsm4(a_lo, &s_down_lo[(warp_m * 16) + a_row][kk + a_col]);

#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int n_off = (warp_n * 32) + (np * 16);
        std::uint32_t bf[4];
        std::uint32_t bg[4];
        DualGateLdsm4(bf, &s_fw[n_off + b_row][kk + b_col]);
        DualGateLdsm4(bg, &s_gw[n_off + b_row][kk + b_col]);
        DualGateMma16x8x16Bf16(f_acc[np * 2 + 0], a_lo, bf[0], bf[1]);
        DualGateMma16x8x16Bf16(f_acc[np * 2 + 0], a_mid, bf[0], bf[1]);
        DualGateMma16x8x16Bf16(f_acc[np * 2 + 0], a_hi, bf[0], bf[1]);
        DualGateMma16x8x16Bf16(f_acc[np * 2 + 1], a_lo, bf[2], bf[3]);
        DualGateMma16x8x16Bf16(f_acc[np * 2 + 1], a_mid, bf[2], bf[3]);
        DualGateMma16x8x16Bf16(f_acc[np * 2 + 1], a_hi, bf[2], bf[3]);
        DualGateMma16x8x16Bf16(g_acc[np * 2 + 0], a_lo, bg[0], bg[1]);
        DualGateMma16x8x16Bf16(g_acc[np * 2 + 0], a_mid, bg[0], bg[1]);
        DualGateMma16x8x16Bf16(g_acc[np * 2 + 0], a_hi, bg[0], bg[1]);
        DualGateMma16x8x16Bf16(g_acc[np * 2 + 1], a_lo, bg[2], bg[3]);
        DualGateMma16x8x16Bf16(g_acc[np * 2 + 1], a_mid, bg[2], bg[3]);
        DualGateMma16x8x16Bf16(g_acc[np * 2 + 1], a_hi, bg[2], bg[3]);
      }
    }
    __syncthreads();
  }

  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int r0 = r_base + (warp_m * 16) + gid;
  const int r1 = r0 + 8;
  const bool vec2_ok =
      ((width & 1) == 0) &&
      (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(m) |
         reinterpret_cast<std::uintptr_t>(out)) &
        7U) == 0U);
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const int col = w_base + (warp_n * 32) + (n * 8) + (tid4 * 2);
    if (col >= width) continue;
    if (r0 < rows) {
      const std::int64_t idx = (static_cast<std::int64_t>(r0) * width) + col;
      if (vec2_ok && (col + 1) < width) {
        const float2 xv = *reinterpret_cast<const float2*>(x + idx);
        const float2 mv = *reinterpret_cast<const float2*>(m + idx);
        const float2 ov =
            make_float2((xv.x - tanhf(f_acc[n][0]) * xv.x) + tanhf(g_acc[n][0]) * mv.x,
                        (xv.y - tanhf(f_acc[n][1]) * xv.y) + tanhf(g_acc[n][1]) * mv.y);
        *reinterpret_cast<float2*>(out + idx) = ov;
      } else {
        out[idx] = (x[idx] - tanhf(f_acc[n][0]) * x[idx]) + tanhf(g_acc[n][0]) * m[idx];
        if (col + 1 < width) {
          out[idx + 1] =
              (x[idx + 1] - tanhf(f_acc[n][1]) * x[idx + 1]) + tanhf(g_acc[n][1]) * m[idx + 1];
        }
      }
    }
    if (r1 < rows) {
      const std::int64_t idx = (static_cast<std::int64_t>(r1) * width) + col;
      if (vec2_ok && (col + 1) < width) {
        const float2 xv = *reinterpret_cast<const float2*>(x + idx);
        const float2 mv = *reinterpret_cast<const float2*>(m + idx);
        const float2 ov =
            make_float2((xv.x - tanhf(f_acc[n][2]) * xv.x) + tanhf(g_acc[n][2]) * mv.x,
                        (xv.y - tanhf(f_acc[n][3]) * xv.y) + tanhf(g_acc[n][3]) * mv.y);
        *reinterpret_cast<float2*>(out + idx) = ov;
      } else {
        out[idx] = (x[idx] - tanhf(f_acc[n][2]) * x[idx]) + tanhf(g_acc[n][2]) * m[idx];
        if (col + 1 < width) {
          out[idx + 1] =
              (x[idx + 1] - tanhf(f_acc[n][3]) * x[idx + 1]) + tanhf(g_acc[n][3]) * m[idx + 1];
        }
      }
    }
  }
#else
  (void)x;
  (void)m;
  (void)down;
  (void)forget_w;
  (void)gain_w;
  (void)out;
  (void)width;
  (void)rows;
  (void)k;
  __trap();
#endif
}

// Tiled prefill kernel (rows > 4) for DualGateProjTanhMix: eliminates
// materializing [width, rows] F32 forget_raw / gain_raw intermediates in DRAM
// by fusing forget_w @ down, gain_w @ down, and (1 - tanh(f)) * x + tanh(g) * m
// into a single 64x64 tiled pass.
template <typename WeightT>
__global__ void __launch_bounds__(256)
    DualGateProjTanhMixTiledKernel(const float* x, const float* m, const float* down,
                                   const WeightT* forget_w, const WeightT* gain_w,
                                   float* __restrict__ out, int width, int rows, int k) {
  ggml_cuda_pdl_lc();
  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");

  // Transposed tiles [BK=16][64 + 4] (stride 68 = multiple of 4 floats = 16B) so
  // the inner loop issues 128-bit LDS.128 loads with zero bank conflicts.
  constexpr int kTileStride = 64 + 4;
  __shared__ float s_down[16][kTileStride];
  __shared__ float s_fw[16][kTileStride];
  __shared__ float s_gw[16][kTileStride];

  const int tid = static_cast<int>(threadIdx.x);
  const int w_base = static_cast<int>(blockIdx.x) * 64;
  const int r_base = static_cast<int>(blockIdx.y) * 64;
  const int ty = tid >> 4;  // 0..15 -> 4 rows
  const int tx = tid & 15;  // 0..15 -> 4 contiguous width elements

  const int load_row = tid >> 2;      // 0..63
  const int load_c = (tid & 3) << 2;  // 0, 4, 8, 12
  const bool down_vec4 = (reinterpret_cast<std::uintptr_t>(down) & 15U) == 0;

  float f_acc[4][4];
  float g_acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      f_acc[i][j] = 0.0f;
      g_acc[i][j] = 0.0f;
    }
  }

  for (int k0 = 0; k0 < k; k0 += 16) {
    const int c_abs = k0 + load_c;
    const bool c_in = c_abs < k;  // k % 8 == 0 guarantees c_abs + 3 < k when c_in

    const int r = r_base + load_row;
    float4 dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (r < rows && c_in) {
      const float* dp = down + (static_cast<std::int64_t>(r) * k) + c_abs;
      if (down_vec4) {
        dv = *reinterpret_cast<const float4*>(dp);
      } else {
        dv = make_float4(dp[0], dp[1], dp[2], dp[3]);
      }
    }
    s_down[load_c + 0][load_row] = dv.x;
    s_down[load_c + 1][load_row] = dv.y;
    s_down[load_c + 2][load_row] = dv.z;
    s_down[load_c + 3][load_row] = dv.w;

    const int w = w_base + load_row;
    float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 gv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (w < width && c_in) {
      const std::int64_t w_off = (static_cast<std::int64_t>(w) * k) + c_abs;
      if constexpr (std::is_same_v<WeightT, float>) {
        fv = *reinterpret_cast<const float4*>(forget_w + w_off);
        gv = *reinterpret_cast<const float4*>(gain_w + w_off);
      } else if constexpr (std::is_same_v<WeightT, nv_bfloat16>) {
        const uint2 fu = *reinterpret_cast<const uint2*>(forget_w + w_off);
        const uint2 gu = *reinterpret_cast<const uint2*>(gain_w + w_off);
        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&fu.x));
        const float2 f23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&fu.y));
        const float2 g01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&gu.x));
        const float2 g23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&gu.y));
        fv = make_float4(f01.x, f01.y, f23.x, f23.y);
        gv = make_float4(g01.x, g01.y, g23.x, g23.y);
      } else {
        const uint2 fu = *reinterpret_cast<const uint2*>(forget_w + w_off);
        const uint2 gu = *reinterpret_cast<const uint2*>(gain_w + w_off);
        const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&fu.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&fu.y));
        const float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gu.x));
        const float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gu.y));
        fv = make_float4(f01.x, f01.y, f23.x, f23.y);
        gv = make_float4(g01.x, g01.y, g23.x, g23.y);
      }
    }
    s_fw[load_c + 0][load_row] = fv.x;
    s_fw[load_c + 1][load_row] = fv.y;
    s_fw[load_c + 2][load_row] = fv.z;
    s_fw[load_c + 3][load_row] = fv.w;
    s_gw[load_c + 0][load_row] = gv.x;
    s_gw[load_c + 1][load_row] = gv.y;
    s_gw[load_c + 2][load_row] = gv.z;
    s_gw[load_c + 3][load_row] = gv.w;

    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      const float4 dr = *reinterpret_cast<const float4*>(&s_down[kk][ty << 2]);
      const float4 fr = *reinterpret_cast<const float4*>(&s_fw[kk][tx << 2]);
      const float4 gr = *reinterpret_cast<const float4*>(&s_gw[kk][tx << 2]);
      const float d_arr[4] = {dr.x, dr.y, dr.z, dr.w};
      const float f_arr[4] = {fr.x, fr.y, fr.z, fr.w};
      const float g_arr[4] = {gr.x, gr.y, gr.z, gr.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          f_acc[i][j] = fmaf(d_arr[i], f_arr[j], f_acc[i][j]);
          g_acc[i][j] = fmaf(d_arr[i], g_arr[j], g_acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  const int w0 = w_base + (tx << 2);
  const bool vec4_ok =
      ((width & 3) == 0) && ((w0 + 3) < width) &&
      (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(m) |
         reinterpret_cast<std::uintptr_t>(out)) &
        15U) == 0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r_base + (ty << 2) + i;
    if (r >= rows) continue;
    const std::int64_t row_off = static_cast<std::int64_t>(r) * width;
    if (vec4_ok) {
      const std::int64_t idx = row_off + w0;
      const float4 xv = *reinterpret_cast<const float4*>(x + idx);
      const float4 mv = *reinterpret_cast<const float4*>(m + idx);
      const float4 ov = make_float4((xv.x - tanhf(f_acc[i][0]) * xv.x) + tanhf(g_acc[i][0]) * mv.x,
                                    (xv.y - tanhf(f_acc[i][1]) * xv.y) + tanhf(g_acc[i][1]) * mv.y,
                                    (xv.z - tanhf(f_acc[i][2]) * xv.z) + tanhf(g_acc[i][2]) * mv.z,
                                    (xv.w - tanhf(f_acc[i][3]) * xv.w) + tanhf(g_acc[i][3]) * mv.w);
      *reinterpret_cast<float4*>(out + idx) = ov;
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int w = w0 + j;
        if (w < width) {
          const std::int64_t idx = row_off + w;
          const float xv = x[idx];
          const float mv = m[idx];
          out[idx] = (xv - tanhf(f_acc[i][j]) * xv) + tanhf(g_acc[i][j]) * mv;
        }
      }
    }
  }
}

namespace {

template <bool kMultiQ>
bool BlockMixOptInSmem(int device, std::size_t need_smem) {
  static std::array<std::atomic<std::size_t>, 64> configured{};
  static std::mutex mu;
  if (device < 0 || device >= 64) return false;
  const auto idx = static_cast<std::size_t>(device);
  if (configured[idx].load(std::memory_order_acquire) >= need_smem) return true;
  std::lock_guard<std::mutex> lock(mu);
  if (configured[idx].load(std::memory_order_relaxed) >= need_smem) return true;
  if (cudaFuncSetAttribute(BlockMixKernel<kMultiQ>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(need_smem)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  configured[idx].store(need_smem, std::memory_order_release);
  return true;
}

bool BlockMixClusterPdlSupported(int device) {
  if (device < 0 || device >= 64) return false;
  static std::array<std::atomic<int>, 64> cache{};
  const int cached = cache[static_cast<std::size_t>(device)].load(std::memory_order_relaxed);
  if (cached != 0) return cached == 2;
  bool ok = false;
  if (::llmp::kernels::device::HasFeatures(device, execution::kClusters)) {
    cudaFuncAttributes attr{};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kBlockMixCluster);
    config.blockDim = dim3(kBlockMixClusterThreads);
    cudaLaunchAttribute cluster_attr{};
    cluster_attr.id = cudaLaunchAttributeClusterDimension;
    cluster_attr.val.clusterDim = {kBlockMixCluster, 1, 1};
    config.attrs = &cluster_attr;
    config.numAttrs = 1;
    int active = 0;
    const cudaError_t queried =
        cudaOccupancyMaxActiveClusters(&active, BlockMixClusterKernel, &config);
    if (queried != cudaSuccess) {
      (void)cudaGetLastError();
    } else if (active > 0) {
      const cudaError_t attr_err = cudaFuncGetAttributes(&attr, BlockMixClusterKernel);
      if (attr_err != cudaSuccess) {
        (void)cudaGetLastError();
      } else {
        ok = attr.binaryVersion >= 90 && attr.ptxVersion >= 90;
      }
    }
  }
  cache[static_cast<std::size_t>(device)].store(ok ? 2 : 1, std::memory_order_relaxed);
  return ok;
}

bool IsStaticWeightTensor(const ggml_tensor* t) {
  return t != nullptr && t->op == GGML_OP_NONE && t->view_src == nullptr &&
         (t->flags & GGML_TENSOR_FLAG_INPUT) == 0;
}

}  // namespace

std::expected<void, KernelFailure> RunBlockMix(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckBlockMix(node); !checked) return checked;
  const int device = launch.device();
  const auto& dev_info = ggml_cuda_info().devices[device];
  const std::size_t max_smem = dev_info.smpb;
  const std::size_t max_smem_optin = dev_info.smpbo;
  return launch.Run(
      base::Bytes(0), [node, device, max_smem, max_smem_optin](ggml_backend_cuda_context& context) {
        const bool cluster_ok = BlockMixClusterPdlSupported(device);
        const ggml_tensor* entries = node->src[0];
        const ggml_tensor* queries = node->src[1];
        const ggml_tensor* partial = node->src[2];
        const int w = static_cast<int>(entries->ne[0]);
        const int n_entries = static_cast<int>(entries->ne[1]);
        const int total_n = n_entries + (partial != nullptr ? 1 : 0);
        const int rows = static_cast<int>(entries->ne[2]);
        const int q = static_cast<int>(queries->ne[1]);
        const float eps = LlmpOpFloat(node, 0);
        const std::int64_t e_s1 = static_cast<std::int64_t>(entries->nb[1] / sizeof(float));
        const std::int64_t e_s2 = static_cast<std::int64_t>(entries->nb[2] / sizeof(float));
        const std::uintptr_t align_mask =
            reinterpret_cast<std::uintptr_t>(entries->data) |
            reinterpret_cast<std::uintptr_t>(queries->data) |
            reinterpret_cast<std::uintptr_t>(node->data) |
            (partial != nullptr ? reinterpret_cast<std::uintptr_t>(partial->data) : 0U);
        const bool vec4 =
            ((w & 3) == 0) && ((e_s1 & 3) == 0) && ((e_s2 & 3) == 0) && ((align_mask & 15U) == 0);
        const int w4 = w >> 2;
        const int cluster_iters = (w4 + 255) >> 8;
        const std::size_t cluster_smem =
            static_cast<std::size_t>(total_n) * static_cast<std::size_t>(cluster_iters) *
            static_cast<std::size_t>(kBlockMixClusterThreads) * sizeof(float4);
        if (cluster_ok && vec4 && rows <= 4 && w4 >= 256 &&
            (cluster_smem + sizeof(BlockMixClusterSmem)) <= max_smem) {
          cudaLaunchConfig_t config{};
          config.gridDim = dim3(static_cast<unsigned>(rows) * kBlockMixCluster);
          config.blockDim = dim3(kBlockMixClusterThreads);
          config.dynamicSmemBytes = cluster_smem;
          config.stream = context.stream();
          cudaLaunchAttribute attrs[2]{};
          attrs[0].id = cudaLaunchAttributeClusterDimension;
          attrs[0].val.clusterDim = {kBlockMixCluster, 1, 1};
          unsigned num_attrs = 1;
#if defined(GGML_CUDA_USE_PDL)
          if (ggml_cuda_kernel_can_use_pdl(reinterpret_cast<const void*>(BlockMixClusterKernel))) {
            attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
            ++num_attrs;
          }
#endif
          config.attrs = attrs;
          config.numAttrs = num_attrs;
          const bool preload_queries = IsStaticWeightTensor(queries);
          CUDA_CHECK(cudaLaunchKernelEx(
              &config, BlockMixClusterKernel, static_cast<const float*>(entries->data),
              static_cast<const float*>(queries->data),
              partial != nullptr ? static_cast<const float*>(partial->data) : nullptr,
              static_cast<float*>(node->data), w, n_entries, total_n, q, e_s1, e_s2, eps,
              preload_queries));
          return;
        }
        const std::size_t need_smem =
            static_cast<std::size_t>(total_n) * static_cast<std::size_t>(w) * sizeof(float);
        bool use_smem = false;
        if (vec4 && (need_smem + sizeof(BlockMixStaticSmem)) <= max_smem) {
          use_smem = true;
        } else if (vec4 && (need_smem + sizeof(BlockMixStaticSmem)) <= max_smem_optin) {
          use_smem = q > 1 ? BlockMixOptInSmem<true>(device, need_smem)
                           : BlockMixOptInSmem<false>(device, need_smem);
        }
        const std::size_t smem_bytes = use_smem ? need_smem : 0U;
        const auto lp = ggml_cuda_kernel_launch_params(dim3(static_cast<unsigned>(rows)), dim3(256),
                                                       smem_bytes, context.stream());
        if (q > 1) {
          ggml_cuda_kernel_launch(
              BlockMixKernel<true>, lp, static_cast<const float*>(entries->data),
              static_cast<const float*>(queries->data),
              partial != nullptr ? static_cast<const float*>(partial->data) : nullptr,
              static_cast<float*>(node->data), w, n_entries, total_n, q, e_s1, e_s2, eps, use_smem);
        } else {
          ggml_cuda_kernel_launch(
              BlockMixKernel<false>, lp, static_cast<const float*>(entries->data),
              static_cast<const float*>(queries->data),
              partial != nullptr ? static_cast<const float*>(partial->data) : nullptr,
              static_cast<float*>(node->data), w, n_entries, total_n, q, e_s1, e_s2, eps, use_smem);
        }
      });
}

namespace {

template <bool kMultiQ>
bool BlockMixRmsNormOptInSmem(int device, std::size_t need_smem) {
  static std::array<std::atomic<std::size_t>, 64> configured{};
  static std::mutex mu;
  if (device < 0 || device >= 64) return false;
  const auto idx = static_cast<std::size_t>(device);
  if (configured[idx].load(std::memory_order_acquire) >= need_smem) return true;
  std::lock_guard<std::mutex> lock(mu);
  if (configured[idx].load(std::memory_order_relaxed) >= need_smem) return true;
  if (cudaFuncSetAttribute(BlockMixRmsNormKernel<kMultiQ>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(need_smem)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  configured[idx].store(need_smem, std::memory_order_release);
  return true;
}

template <bool kMultiQ>
bool BlockMixRmsNormClusterPdlSupported(int device) {
  if (device < 0 || device >= 64) return false;
  static std::array<std::atomic<int>, 64> cache{};
  const int cached = cache[static_cast<std::size_t>(device)].load(std::memory_order_relaxed);
  if (cached != 0) return cached == 2;
  bool ok = false;
  if (::llmp::kernels::device::HasFeatures(device, execution::kClusters)) {
    cudaFuncAttributes attr{};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kBlockMixCluster);
    config.blockDim = dim3(kBlockMixClusterThreads);
    cudaLaunchAttribute cluster_attr{};
    cluster_attr.id = cudaLaunchAttributeClusterDimension;
    cluster_attr.val.clusterDim = {kBlockMixCluster, 1, 1};
    config.attrs = &cluster_attr;
    config.numAttrs = 1;
    int active = 0;
    const cudaError_t queried =
        cudaOccupancyMaxActiveClusters(&active, BlockMixRmsNormClusterKernel<kMultiQ>, &config);
    if (queried != cudaSuccess) {
      (void)cudaGetLastError();
    } else if (active > 0) {
      const cudaError_t attr_err =
          cudaFuncGetAttributes(&attr, BlockMixRmsNormClusterKernel<kMultiQ>);
      if (attr_err != cudaSuccess) {
        (void)cudaGetLastError();
      } else {
        ok = attr.binaryVersion >= 90 && attr.ptxVersion >= 90;
      }
    }
  }
  cache[static_cast<std::size_t>(device)].store(ok ? 2 : 1, std::memory_order_relaxed);
  return ok;
}

template <bool kMultiQ>
void LaunchBlockMixRmsNorm(ggml_backend_cuda_context& context, int device, std::size_t max_smem,
                           std::size_t max_smem_optin, const ggml_tensor* mix,
                           const BlockMixNormOutputs& norm, bool emit_mix, bool vec4) {
  const ggml_tensor* entries = mix->src[0];
  const ggml_tensor* queries = mix->src[1];
  const ggml_tensor* partial = mix->src[2];
  const int w = static_cast<int>(entries->ne[0]);
  const int n_entries = static_cast<int>(entries->ne[1]);
  const int total_n = n_entries + (partial != nullptr ? 1 : 0);
  const int rows = static_cast<int>(entries->ne[2]);
  const int q = static_cast<int>(queries->ne[1]);
  const float eps = LlmpOpFloat(mix, 0);
  const std::int64_t e_s1 = static_cast<std::int64_t>(entries->nb[1] / sizeof(float));
  const std::int64_t e_s2 = static_cast<std::int64_t>(entries->nb[2] / sizeof(float));
  float* mix_out = emit_mix ? static_cast<float*>(mix->data) : nullptr;
  const int smem_slots = total_n > q ? total_n : q;
  const int w4 = w >> 2;
  const int cluster_iters = (w4 + 255) >> 8;
  const std::size_t cluster_smem =
      static_cast<std::size_t>(smem_slots) * static_cast<std::size_t>(cluster_iters) *
      static_cast<std::size_t>(kBlockMixClusterThreads) * sizeof(float4);
  if (BlockMixRmsNormClusterPdlSupported<kMultiQ>(device) && vec4 && rows <= 4 && w4 >= 256 &&
      (cluster_smem + sizeof(BlockMixClusterSmem)) <= max_smem) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned>(rows) * kBlockMixCluster);
    config.blockDim = dim3(kBlockMixClusterThreads);
    config.dynamicSmemBytes = cluster_smem;
    config.stream = context.stream();
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {kBlockMixCluster, 1, 1};
    unsigned num_attrs = 1;
#if defined(GGML_CUDA_USE_PDL)
    if (ggml_cuda_kernel_can_use_pdl(
            reinterpret_cast<const void*>(BlockMixRmsNormClusterKernel<kMultiQ>))) {
      attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
      ++num_attrs;
    }
#endif
    config.attrs = attrs;
    config.numAttrs = num_attrs;
    const bool preload_queries = IsStaticWeightTensor(queries);
    CUDA_CHECK(cudaLaunchKernelEx(
        &config, BlockMixRmsNormClusterKernel<kMultiQ>, static_cast<const float*>(entries->data),
        static_cast<const float*>(queries->data),
        partial != nullptr ? static_cast<const float*>(partial->data) : nullptr, mix_out, norm, w,
        n_entries, total_n, q, e_s1, e_s2, eps, preload_queries));
    return;
  }
  const std::size_t need_smem =
      static_cast<std::size_t>(smem_slots) * static_cast<std::size_t>(w) * sizeof(float);
  bool use_smem = false;
  if (vec4 && (need_smem + sizeof(BlockMixStaticSmem)) <= max_smem) {
    use_smem = true;
  } else if (vec4 && (need_smem + sizeof(BlockMixStaticSmem)) <= max_smem_optin) {
    use_smem = BlockMixRmsNormOptInSmem<kMultiQ>(device, need_smem);
  }
  const std::size_t smem_bytes = use_smem ? need_smem : 0U;
  ggml_cuda_kernel_launch(BlockMixRmsNormKernel<kMultiQ>,
                          ggml_cuda_kernel_launch_params(dim3(static_cast<unsigned>(rows)),
                                                         dim3(256), smem_bytes, context.stream()),
                          static_cast<const float*>(entries->data),
                          static_cast<const float*>(queries->data),
                          partial != nullptr ? static_cast<const float*>(partial->data) : nullptr,
                          mix_out, norm, w, n_entries, total_n, q, e_s1, e_s2, eps, use_smem, vec4);
}

}  // namespace

std::expected<void, KernelFailure> RunBlockMixRmsNorm(LaunchContext& launch,
                                                      std::span<ggml_tensor* const> nodes,
                                                      bool emit_mix, bool emit_f32_with_bf16) {
  std::array<const ggml_tensor*, 13> cnodes{};
  if (nodes.size() > cnodes.size()) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kRejected,
                      .detail = "llmp.block_mix_rms_norm accepts at most 13 nodes"});
  }
  for (std::size_t i = 0; i < nodes.size(); ++i) cnodes[i] = nodes[i];
  if (auto checked =
          CheckBlockMixRmsNorm(std::span<const ggml_tensor* const>(cnodes.data(), nodes.size()),
                               emit_mix, emit_f32_with_bf16);
      !checked) {
    return checked;
  }

  const ggml_tensor* mix = nodes[0];
  const int q = static_cast<int>(mix->ne[1]);
  BlockMixNormOutputs norm{};
  std::size_t idx = 1;
  for (int k = 0; k < q; ++k) {
    ggml_tensor* n_node = nodes[idx++];
    float neps = 0.0f;
    std::memcpy(&neps, n_node->op_params, sizeof(float));
    norm.norm_eps[k] = neps;
    ggml_tensor* m_node = nullptr;
    if (idx < nodes.size() && nodes[idx]->op == GGML_OP_MUL) {
      m_node = nodes[idx++];
      const ggml_tensor* w_node = m_node->src[0] == n_node ? m_node->src[1] : m_node->src[0];
      norm.weight[k] = static_cast<const float*>(w_node->data);
    }
    ggml_tensor* b_node = nullptr;
    if (m_node != nullptr && idx < nodes.size() && LlmpOpOf(nodes[idx]) == LlmpOp::kBf16) {
      b_node = nodes[idx++];
      norm.bf16_out[k] = static_cast<__nv_bfloat16*>(b_node->data);
    }
    ggml_tensor* f32_node = m_node != nullptr ? m_node : n_node;
    if (b_node == nullptr || emit_f32_with_bf16) {
      norm.f32_out[k] = static_cast<float*>(f32_node->data);
    }
  }

  const int device = launch.device();
  const auto& dev_info = ggml_cuda_info().devices[device];
  const std::size_t max_smem = dev_info.smpb;
  const std::size_t max_smem_optin = dev_info.smpbo;
  return launch.Run(base::Bytes(0), [mix, norm, emit_mix, q, device, max_smem,
                                     max_smem_optin](ggml_backend_cuda_context& context) {
    const ggml_tensor* entries = mix->src[0];
    const ggml_tensor* queries = mix->src[1];
    const ggml_tensor* partial = mix->src[2];
    const int w = static_cast<int>(entries->ne[0]);
    const std::int64_t e_s1 = static_cast<std::int64_t>(entries->nb[1] / sizeof(float));
    const std::int64_t e_s2 = static_cast<std::int64_t>(entries->nb[2] / sizeof(float));
    std::uintptr_t align16 =
        reinterpret_cast<std::uintptr_t>(entries->data) |
        reinterpret_cast<std::uintptr_t>(queries->data) |
        (partial != nullptr ? reinterpret_cast<std::uintptr_t>(partial->data) : 0U) |
        (emit_mix ? reinterpret_cast<std::uintptr_t>(mix->data) : 0U);
    std::uintptr_t align8 = 0U;
    for (int k = 0; k < q; ++k) {
      if (norm.weight[k] != nullptr) {
        align16 |= reinterpret_cast<std::uintptr_t>(norm.weight[k]);
      }
      if (norm.f32_out[k] != nullptr) {
        align16 |= reinterpret_cast<std::uintptr_t>(norm.f32_out[k]);
      }
      if (norm.bf16_out[k] != nullptr) {
        align8 |= reinterpret_cast<std::uintptr_t>(norm.bf16_out[k]);
      }
    }
    const bool vec4 = ((w & 3) == 0) && ((e_s1 & 3) == 0) && ((e_s2 & 3) == 0) &&
                      ((align16 & 15U) == 0) && ((align8 & 7U) == 0);
    if (q == 1) {
      LaunchBlockMixRmsNorm<false>(context, device, max_smem, max_smem_optin, mix, norm, emit_mix,
                                   vec4);
    } else {
      LaunchBlockMixRmsNorm<true>(context, device, max_smem, max_smem_optin, mix, norm, emit_mix,
                                  vec4);
    }
  });
}

std::expected<void, KernelFailure> RunWriteSlots(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckWriteSlots(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* r = node->src[0];
    const int count = LlmpOpInt(node, 0);
    const int w = static_cast<int>(r->ne[0]);
    const int streams = static_cast<int>(r->ne[1]);
    const std::int64_t rows = r->ne[2];
    int slots[7] = {-1, -1, -1, -1, -1, -1, -1};
    const void* vals[7] = {};
    std::uintptr_t align_mask =
        reinterpret_cast<std::uintptr_t>(r->data) | reinterpret_cast<std::uintptr_t>(node->data);
    for (int k = 0; k < count; ++k) {
      vals[k] = node->src[1 + k]->data;
      slots[k] = LlmpOpInt(node, 1 + k);
      align_mask |= reinterpret_cast<std::uintptr_t>(vals[k]);
    }
    const bool in_place = node->data == r->data;
    if (in_place) {
      int uniq_count = 0;
      int uniq_slots[7] = {-1, -1, -1, -1, -1, -1, -1};
      const void* uniq_vals[7] = {};
      for (int k = 0; k < count; ++k) {
        int found = -1;
        for (int j = 0; j < uniq_count; ++j) {
          if (uniq_slots[j] == slots[k]) {
            found = j;
            break;
          }
        }
        if (found >= 0) {
          uniq_vals[found] = vals[k];
        } else {
          uniq_slots[uniq_count] = slots[k];
          uniq_vals[uniq_count] = vals[k];
          ++uniq_count;
        }
      }
      const dim3 grid(static_cast<unsigned>(uniq_count), static_cast<unsigned>(rows));
      const auto lp = ggml_cuda_kernel_launch_params(grid, dim3(256), 0, context.stream());
      if ((w & 3) == 0 && (align_mask & 15U) == 0) {
        ggml_cuda_kernel_launch(WriteSlotsInPlaceVec4Kernel2D, lp, static_cast<float4*>(node->data),
                                w >> 2, streams, uniq_slots[0],
                                static_cast<const float4*>(uniq_vals[0]), uniq_slots[1],
                                static_cast<const float4*>(uniq_vals[1]), uniq_slots[2],
                                static_cast<const float4*>(uniq_vals[2]), uniq_slots[3],
                                static_cast<const float4*>(uniq_vals[3]), uniq_slots[4],
                                static_cast<const float4*>(uniq_vals[4]), uniq_slots[5],
                                static_cast<const float4*>(uniq_vals[5]), uniq_slots[6],
                                static_cast<const float4*>(uniq_vals[6]));
      } else {
        ggml_cuda_kernel_launch(WriteSlotsInPlaceScalarKernel2D, lp,
                                static_cast<float*>(node->data), w, streams, uniq_slots[0],
                                static_cast<const float*>(uniq_vals[0]), uniq_slots[1],
                                static_cast<const float*>(uniq_vals[1]), uniq_slots[2],
                                static_cast<const float*>(uniq_vals[2]), uniq_slots[3],
                                static_cast<const float*>(uniq_vals[3]), uniq_slots[4],
                                static_cast<const float*>(uniq_vals[4]), uniq_slots[5],
                                static_cast<const float*>(uniq_vals[5]), uniq_slots[6],
                                static_cast<const float*>(uniq_vals[6]));
      }
      return;
    }
    const dim3 grid(static_cast<unsigned>(streams), static_cast<unsigned>(rows));
    const auto lp = ggml_cuda_kernel_launch_params(grid, dim3(256), 0, context.stream());
    if ((w & 3) == 0 && (align_mask & 15U) == 0) {
      const int w4 = w >> 2;
      ggml_cuda_kernel_launch(
          WriteSlotsVec4Kernel2D, lp, static_cast<const float4*>(r->data),
          static_cast<float4*>(node->data), w4, streams, count, slots[0],
          static_cast<const float4*>(vals[0]), slots[1], static_cast<const float4*>(vals[1]),
          slots[2], static_cast<const float4*>(vals[2]), slots[3],
          static_cast<const float4*>(vals[3]), slots[4], static_cast<const float4*>(vals[4]),
          slots[5], static_cast<const float4*>(vals[5]), slots[6],
          static_cast<const float4*>(vals[6]));
    } else {
      ggml_cuda_kernel_launch(
          WriteSlotsScalarKernel2D, lp, static_cast<const float*>(r->data),
          static_cast<float*>(node->data), w, streams, count, slots[0],
          static_cast<const float*>(vals[0]), slots[1], static_cast<const float*>(vals[1]),
          slots[2], static_cast<const float*>(vals[2]), slots[3],
          static_cast<const float*>(vals[3]), slots[4], static_cast<const float*>(vals[4]),
          slots[5], static_cast<const float*>(vals[5]), slots[6],
          static_cast<const float*>(vals[6]));
    }
  });
}

namespace {

template <bool kBf16Out>
void LaunchDualRmsNormConcat(ggml_backend_cuda_context& context, const float* a, const float* b,
                             void* out, int w, int rows, float eps) {
  const auto lp = ggml_cuda_kernel_launch_params(dim3(static_cast<unsigned>(rows), 2U), dim3(256),
                                                 0, context.stream());
  const bool vec4 =
      ((w & 3) == 0) &&
      (((reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b)) & 15U) == 0) &&
      ((reinterpret_cast<std::uintptr_t>(out) & (kBf16Out ? 7U : 15U)) == 0);
  const int w4 = w >> 2;
  if (vec4 && w4 <= 1024) {
    const int vpt = (w4 + 255) >> 8;
    switch (vpt) {
      case 1:
        ggml_cuda_kernel_launch(DualRmsNormConcatVec256Kernel<kBf16Out, 1>, lp, a, b, out, w, eps);
        return;
      case 2:
        ggml_cuda_kernel_launch(DualRmsNormConcatVec256Kernel<kBf16Out, 2>, lp, a, b, out, w, eps);
        return;
      case 3:
        ggml_cuda_kernel_launch(DualRmsNormConcatVec256Kernel<kBf16Out, 3>, lp, a, b, out, w, eps);
        return;
      case 4:
        ggml_cuda_kernel_launch(DualRmsNormConcatVec256Kernel<kBf16Out, 4>, lp, a, b, out, w, eps);
        return;
      default:
        break;
    }
  }
  ggml_cuda_kernel_launch(DualRmsNormConcatKernel<kBf16Out>, lp, a, b, out, w, eps);
}

}  // namespace

std::expected<void, KernelFailure> RunDualRmsNormConcat(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckDualRmsNormConcat(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* a = node->src[0];
    const ggml_tensor* b = node->src[1];
    LaunchDualRmsNormConcat<false>(
        context, static_cast<const float*>(a->data), static_cast<const float*>(b->data), node->data,
        static_cast<int>(a->ne[0]), static_cast<int>(a->ne[1]), LlmpOpFloat(node, 0));
  });
}

std::expected<void, KernelFailure> RunDualRmsNormConcatBf16(LaunchContext& launch,
                                                            ggml_tensor* dual, ggml_tensor* bf16) {
  if (auto checked = CheckDualRmsNormConcatBf16(dual, bf16); !checked) return checked;
  return launch.Run(base::Bytes(0), [dual, bf16](ggml_backend_cuda_context& context) {
    const ggml_tensor* a = dual->src[0];
    const ggml_tensor* b = dual->src[1];
    LaunchDualRmsNormConcat<true>(
        context, static_cast<const float*>(a->data), static_cast<const float*>(b->data), bf16->data,
        static_cast<int>(a->ne[0]), static_cast<int>(a->ne[1]), LlmpOpFloat(dual, 0));
  });
}

namespace {

template <bool kBf16Out, int kVpt>
bool BlockMixDualOptInSmem(int device, std::size_t need_smem) {
  static std::array<std::atomic<std::size_t>, 64> configured{};
  static std::mutex mu;
  if (device < 0 || device >= 64) return false;
  const auto idx = static_cast<std::size_t>(device);
  if (configured[idx].load(std::memory_order_acquire) >= need_smem) return true;
  std::lock_guard<std::mutex> lock(mu);
  if (configured[idx].load(std::memory_order_relaxed) >= need_smem) return true;
  if (cudaFuncSetAttribute(BlockMixDualRmsNormConcatKernel<kBf16Out, kVpt>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(need_smem)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  configured[idx].store(need_smem, std::memory_order_release);
  return true;
}

template <bool kBf16Out>
void LaunchBlockMixDualRmsNormConcat(ggml_backend_cuda_context& context, int device,
                                     std::size_t max_smem, std::size_t max_smem_optin,
                                     const ggml_tensor* mix, const ggml_tensor* dual,
                                     void* norm_out) {
  const ggml_tensor* entries = mix->src[0];
  const ggml_tensor* queries = mix->src[1];
  const ggml_tensor* partial = mix->src[2];
  const ggml_tensor* x = dual->src[0];
  const int w = static_cast<int>(entries->ne[0]);
  const int n_entries = static_cast<int>(entries->ne[1]);
  const int total_n = n_entries + (partial != nullptr ? 1 : 0);
  const int rows = static_cast<int>(entries->ne[2]);
  const float mix_eps = LlmpOpFloat(mix, 0);
  const float dual_eps = LlmpOpFloat(dual, 0);
  const std::int64_t e_s1 = static_cast<std::int64_t>(entries->nb[1] / sizeof(float));
  const std::int64_t e_s2 = static_cast<std::int64_t>(entries->nb[2] / sizeof(float));
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(entries->data) |
      reinterpret_cast<std::uintptr_t>(queries->data) | reinterpret_cast<std::uintptr_t>(x->data) |
      reinterpret_cast<std::uintptr_t>(mix->data) |
      (partial != nullptr ? reinterpret_cast<std::uintptr_t>(partial->data) : 0U);
  const bool vec4 = ((w & 3) == 0) && ((e_s1 & 3) == 0) && ((e_s2 & 3) == 0) &&
                    ((align_mask & 15U) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(norm_out) & (kBf16Out ? 7U : 15U)) == 0);
  const int w4 = w >> 2;
  const std::size_t need_smem =
      static_cast<std::size_t>(total_n) * static_cast<std::size_t>(w) * sizeof(float);
  const auto dispatch_vpt = [&]<int kVpt>() {
    bool use_smem = false;
    if constexpr (kVpt > 0) {
      if ((need_smem + sizeof(BlockMixStaticSmem)) <= max_smem) {
        use_smem = true;
      } else if ((need_smem + sizeof(BlockMixStaticSmem)) <= max_smem_optin) {
        use_smem = BlockMixDualOptInSmem<kBf16Out, kVpt>(device, need_smem);
      }
    }
    const std::size_t smem_bytes = use_smem ? need_smem : 0U;
    const auto lp = ggml_cuda_kernel_launch_params(dim3(static_cast<unsigned>(rows)), dim3(256),
                                                   smem_bytes, context.stream());
    ggml_cuda_kernel_launch(
        BlockMixDualRmsNormConcatKernel<kBf16Out, kVpt>, lp,
        static_cast<const float*>(entries->data), static_cast<const float*>(queries->data),
        partial != nullptr ? static_cast<const float*>(partial->data) : nullptr,
        static_cast<const float*>(x->data), static_cast<float*>(mix->data), norm_out, w, n_entries,
        total_n, e_s1, e_s2, mix_eps, dual_eps, use_smem);
  };
  if (vec4 && w4 <= 1024) {
    const int vpt = (w4 + 255) >> 8;
    switch (vpt) {
      case 1:
        dispatch_vpt.template operator()<1>();
        return;
      case 2:
        dispatch_vpt.template operator()<2>();
        return;
      case 3:
        dispatch_vpt.template operator()<3>();
        return;
      case 4:
        dispatch_vpt.template operator()<4>();
        return;
      default:
        break;
    }
  }
  dispatch_vpt.template operator()<0>();
}

}  // namespace

std::expected<void, KernelFailure> RunBlockMixDualRmsNormConcat(LaunchContext& launch,
                                                                ggml_tensor* mix, ggml_tensor* dual,
                                                                ggml_tensor* bf16) {
  if (auto checked = CheckBlockMixDualRmsNormConcat(mix, dual, bf16); !checked) return checked;
  const int device = launch.device();
  const auto& dev_info = ggml_cuda_info().devices[device];
  const std::size_t max_smem = dev_info.smpb;
  const std::size_t max_smem_optin = dev_info.smpbo;
  return launch.Run(base::Bytes(0), [mix, dual, bf16, device, max_smem,
                                     max_smem_optin](ggml_backend_cuda_context& context) {
    if (bf16 != nullptr) {
      LaunchBlockMixDualRmsNormConcat<true>(context, device, max_smem, max_smem_optin, mix, dual,
                                            bf16->data);
    } else {
      LaunchBlockMixDualRmsNormConcat<false>(context, device, max_smem, max_smem_optin, mix, dual,
                                             dual->data);
    }
  });
}

std::expected<void, KernelFailure> RunTanhGateMix(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckTanhGateMix(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* m = node->src[1];
    const ggml_tensor* f = node->src[2];
    const ggml_tensor* g = node->src[3];
    const std::int64_t n = ggml_nelements(node);
    const std::uintptr_t align_mask =
        reinterpret_cast<std::uintptr_t>(x->data) | reinterpret_cast<std::uintptr_t>(m->data) |
        reinterpret_cast<std::uintptr_t>(f->data) | reinterpret_cast<std::uintptr_t>(g->data) |
        reinterpret_cast<std::uintptr_t>(node->data);
    constexpr int threads = 256;
    if ((n & 3) == 0 && (align_mask & 15U) == 0) {
      const std::int64_t n4 = n >> 2;
      ggml_cuda_kernel_launch(
          TanhGateMixVec4Kernel,
          ggml_cuda_kernel_launch_params(dim3(static_cast<unsigned>((n4 + threads - 1) / threads)),
                                         dim3(threads), 0, context.stream()),
          static_cast<const float4*>(x->data), static_cast<const float4*>(m->data),
          static_cast<const float4*>(f->data), static_cast<const float4*>(g->data),
          static_cast<float4*>(node->data), n4);
    } else {
      ggml_cuda_kernel_launch(
          TanhGateMixScalarKernel,
          ggml_cuda_kernel_launch_params(dim3(static_cast<unsigned>((n + threads - 1) / threads)),
                                         dim3(threads), 0, context.stream()),
          static_cast<const float*>(x->data), static_cast<const float*>(m->data),
          static_cast<const float*>(f->data), static_cast<const float*>(g->data),
          static_cast<float*>(node->data), n);
    }
  });
}

namespace {

bool DualGateMmaBf16Supported(int device) {
  if (device < 0 || device >= 64) return false;
  static std::array<std::atomic<int>, 64> cache{};
  const int cached = cache[static_cast<std::size_t>(device)].load(std::memory_order_relaxed);
  if (cached != 0) return cached == 2;
  cudaFuncAttributes attr{};
  bool ok = false;
  if (cudaFuncGetAttributes(&attr, DualGateProjTanhMixMmaKernel) != cudaSuccess) {
    (void)cudaGetLastError();
  } else {
    ok = attr.binaryVersion >= 80 && attr.ptxVersion >= 80;
  }
  cache[static_cast<std::size_t>(device)].store(ok ? 2 : 1, std::memory_order_relaxed);
  return ok;
}

}  // namespace

std::expected<void, KernelFailure> RunDualGateProjTanhMix(LaunchContext& launch,
                                                          ggml_tensor* node) {
  if (auto checked = CheckDualGateProjTanhMix(node); !checked) return checked;
  const int device = launch.device();
  return launch.Run(base::Bytes(0), [node, device](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* m = node->src[1];
    const ggml_tensor* down = node->src[2];
    const ggml_tensor* forget_w = node->src[3];
    const ggml_tensor* gain_w = node->src[4];
    const int width = static_cast<int>(x->ne[0]);
    const int rows = static_cast<int>(x->ne[1]);
    const int k = static_cast<int>(down->ne[0]);
    const auto* xp = static_cast<const float*>(x->data);
    const auto* mp = static_cast<const float*>(m->data);
    const auto* dp = static_cast<const float*>(down->data);
    auto* op = static_cast<float*>(node->data);
    if (rows > 4) {
      const dim3 grid(static_cast<unsigned>((width + 63) / 64),
                      static_cast<unsigned>((rows + 63) / 64));
      const auto params =
          ggml_cuda_kernel_launch_params(grid, dim3(256), std::size_t{0}, context.stream());
      if (forget_w->type == GGML_TYPE_BF16) {
        const bool mma_ok = DualGateMmaBf16Supported(device) && (k >= 16) && ((k & 15) == 0) &&
                            (((reinterpret_cast<std::uintptr_t>(dp) |
                               reinterpret_cast<std::uintptr_t>(forget_w->data) |
                               reinterpret_cast<std::uintptr_t>(gain_w->data)) &
                              15U) == 0U);
        if (mma_ok) {
          ggml_cuda_kernel_launch(DualGateProjTanhMixMmaKernel, params, xp, mp, dp,
                                  static_cast<const nv_bfloat16*>(forget_w->data),
                                  static_cast<const nv_bfloat16*>(gain_w->data), op, width, rows,
                                  k);
        } else {
          ggml_cuda_kernel_launch(DualGateProjTanhMixTiledKernel<nv_bfloat16>, params, xp, mp, dp,
                                  static_cast<const nv_bfloat16*>(forget_w->data),
                                  static_cast<const nv_bfloat16*>(gain_w->data), op, width, rows,
                                  k);
        }
      } else if (forget_w->type == GGML_TYPE_F16) {
        ggml_cuda_kernel_launch(DualGateProjTanhMixTiledKernel<half>, params, xp, mp, dp,
                                static_cast<const half*>(forget_w->data),
                                static_cast<const half*>(gain_w->data), op, width, rows, k);
      } else {
        ggml_cuda_kernel_launch(DualGateProjTanhMixTiledKernel<float>, params, xp, mp, dp,
                                static_cast<const float*>(forget_w->data),
                                static_cast<const float*>(gain_w->data), op, width, rows, k);
      }
      return;
    }
    const dim3 grid(static_cast<unsigned>((width + 31) / 32));
    const dim3 block(256);
    const auto is_static_weight = [](const ggml_tensor* t) {
      return t != nullptr && t->op == GGML_OP_NONE && t->view_src == nullptr &&
             (t->flags & GGML_TENSOR_FLAG_INPUT) == 0;
    };
    const bool fast_k64 = is_static_weight(forget_w) && is_static_weight(gain_w) && (k == 64) &&
                          (forget_w->type != GGML_TYPE_F32) &&
                          ((reinterpret_cast<std::uintptr_t>(dp) & 15U) == 0);
    const std::size_t smem =
        fast_k64 ? 0U
                 : static_cast<std::size_t>(rows) * static_cast<std::size_t>(k) * sizeof(float);
    const auto params = ggml_cuda_kernel_launch_params(grid, block, smem, context.stream());
    const auto dispatch_rows = [&]<typename WeightT>() {
      const auto* fw = static_cast<const WeightT*>(forget_w->data);
      const auto* gw = static_cast<const WeightT*>(gain_w->data);
      if constexpr (!std::is_same_v<WeightT, float>) {
        if (fast_k64) {
          switch (rows) {
            case 1:
              ggml_cuda_kernel_launch(DualGateProjTanhMixK64Kernel<WeightT, 1>, params, xp, mp, dp,
                                      fw, gw, op, width);
              return;
            case 2:
              ggml_cuda_kernel_launch(DualGateProjTanhMixK64Kernel<WeightT, 2>, params, xp, mp, dp,
                                      fw, gw, op, width);
              return;
            case 3:
              ggml_cuda_kernel_launch(DualGateProjTanhMixK64Kernel<WeightT, 3>, params, xp, mp, dp,
                                      fw, gw, op, width);
              return;
            default:
              ggml_cuda_kernel_launch(DualGateProjTanhMixK64Kernel<WeightT, 4>, params, xp, mp, dp,
                                      fw, gw, op, width);
              return;
          }
        }
      }
      switch (rows) {
        case 1:
          ggml_cuda_kernel_launch(DualGateProjTanhMixKernel<WeightT, 1>, params, xp, mp, dp, fw, gw,
                                  op, width, k);
          break;
        case 2:
          ggml_cuda_kernel_launch(DualGateProjTanhMixKernel<WeightT, 2>, params, xp, mp, dp, fw, gw,
                                  op, width, k);
          break;
        case 3:
          ggml_cuda_kernel_launch(DualGateProjTanhMixKernel<WeightT, 3>, params, xp, mp, dp, fw, gw,
                                  op, width, k);
          break;
        default:
          ggml_cuda_kernel_launch(DualGateProjTanhMixKernel<WeightT, 4>, params, xp, mp, dp, fw, gw,
                                  op, width, k);
          break;
      }
    };
    if (forget_w->type == GGML_TYPE_BF16) {
      dispatch_rows.template operator()<nv_bfloat16>();
    } else if (forget_w->type == GGML_TYPE_F16) {
      dispatch_rows.template operator()<half>();
    } else {
      dispatch_rows.template operator()<float>();
    }
  });
}

template <int kSubWarp>
__global__ void __launch_bounds__(256)
    L2ClipSubWarpKernel(const float* x, float* out, const float* head_weight,
                        const float* row_scale, int dim, std::int64_t rows,
                        std::int64_t weight_rows, std::int64_t heads, float threshold, float eps,
                        float rms_eps, float post_scale, bool has_rms_norm, bool has_post_scale) {
  ggml_cuda_pdl_lc();
  const int tid = static_cast<int>(threadIdx.x);
  const int sub_lane = tid & (kSubWarp - 1);
  const int sub_idx = tid / kSubWarp;
  const int subs_per_block = static_cast<int>(blockDim.x) / kSubWarp;
  const std::int64_t row = (static_cast<std::int64_t>(blockIdx.x) * subs_per_block) + sub_idx;
  const int d4 = dim >> 2;
  const bool row_ok = row < rows;
  const bool active = row_ok && (sub_lane < d4);
  const float4* rx4 = row_ok ? reinterpret_cast<const float4*>(x + (row * dim)) : nullptr;
  float4* ro4 = row_ok ? reinterpret_cast<float4*>(out + (row * dim)) : nullptr;
  const float4* rw4 = (row_ok && head_weight != nullptr)
                          ? reinterpret_cast<const float4*>(
                                head_weight + ((weight_rows == 1 ? 0 : (row % weight_rows)) * dim))
                          : nullptr;

  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");

  float4 v = active ? rx4[sub_lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (has_rms_norm) {
    float rms_ss = (v.x * v.x) + (v.y * v.y) + (v.z * v.z) + (v.w * v.w);
#pragma unroll
    for (int mask = kSubWarp >> 1; mask > 0; mask >>= 1) {
      rms_ss += __shfl_xor_sync(0xffffffffu, rms_ss, mask, kSubWarp);
    }
    const float rms_inv = rsqrtf((rms_ss / static_cast<float>(dim)) + rms_eps);
    v.x *= rms_inv;
    v.y *= rms_inv;
    v.z *= rms_inv;
    v.w *= rms_inv;
  }
  if (rw4 != nullptr && active) {
    const float4 w = rw4[sub_lane];
    v.x *= w.x;
    v.y *= w.y;
    v.z *= w.z;
    v.w *= w.w;
  }
  float ss = (v.x * v.x) + (v.y * v.y) + (v.z * v.z) + (v.w * v.w);
#pragma unroll
  for (int mask = kSubWarp >> 1; mask > 0; mask >>= 1) {
    ss += __shfl_xor_sync(0xffffffffu, ss, mask, kSubWarp);
  }
  const float over = fmaxf(1.0f, __fdiv_rn(sqrtf(ss) + eps, threshold));
  const float inv = __fdiv_rn(1.0f, over);
  v.x *= inv;
  v.y *= inv;
  v.z *= inv;
  v.w *= inv;
  if (has_post_scale) {
    v.x *= post_scale;
    v.y *= post_scale;
    v.z *= post_scale;
    v.w *= post_scale;
  }
  if (row_scale != nullptr && row_ok) {
    const float rs = row_scale[row / heads];
    v.x *= rs;
    v.y *= rs;
    v.z *= rs;
    v.w *= rs;
  }
  if (active) ro4[sub_lane] = v;
}

__global__ void __launch_bounds__(256)
    L2ClipKernel(const float* x, float* out, const float* head_weight, const float* row_scale,
                 int dim, std::int64_t rows, std::int64_t weight_rows, std::int64_t heads,
                 float threshold, float eps, float rms_eps, float post_scale, bool has_rms_norm,
                 bool has_post_scale, bool preload_weight) {
  ggml_cuda_pdl_lc();
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps_per_block = static_cast<int>(blockDim.x) >> 5;
  const std::int64_t row = (static_cast<std::int64_t>(blockIdx.x) * warps_per_block) + warp;
  if (row >= rows) return;
  const float* rx = x + (row * dim);
  float* ro = out + (row * dim);
  const float* rw = (head_weight != nullptr)
                        ? (head_weight + ((weight_rows == 1 ? 0 : (row % weight_rows)) * dim))
                        : nullptr;
  std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(out);
  if (head_weight != nullptr) align_mask |= reinterpret_cast<std::uintptr_t>(head_weight);
  const bool vec4 = ((dim & 3) == 0) && ((align_mask & 15U) == 0);
  const int d4 = dim >> 2;
  const bool fast_vec4 = vec4 && (d4 <= 32);
  const bool active4 = lane < d4;

  // Overlap static head_weight L2 prefetch with the preceding kernel before PDL
  // sync without issuing LDG before ACQBULK (RE-069 / pdl_audit.py).
  if (preload_weight && fast_vec4 && rw != nullptr && active4 && (lane & 7) == 0) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const float4*>(rw) + lane));
  }

  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");

  const float rs = (row_scale != nullptr) ? row_scale[row / heads] : 1.0f;

  if (vec4) {
    const auto* rx4 = reinterpret_cast<const float4*>(rx);
    auto* ro4 = reinterpret_cast<float4*>(ro);
    const auto* rw4 = reinterpret_cast<const float4*>(rw);
    if (d4 <= 32) {
      float4 v = active4 ? rx4[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (has_rms_norm) {
        float rms_ss = (v.x * v.x) + (v.y * v.y) + (v.z * v.z) + (v.w * v.w);
        rms_ss = WarpSum32(rms_ss);
        const float rms_inv = rsqrtf((rms_ss / static_cast<float>(dim)) + rms_eps);
        v.x *= rms_inv;
        v.y *= rms_inv;
        v.z *= rms_inv;
        v.w *= rms_inv;
      }
      if (rw4 != nullptr && active4) {
        const float4 w = rw4[lane];
        v.x *= w.x;
        v.y *= w.y;
        v.z *= w.z;
        v.w *= w.w;
      }
      float ss = (v.x * v.x) + (v.y * v.y) + (v.z * v.z) + (v.w * v.w);
      ss = WarpSum32(ss);
      const float over = fmaxf(1.0f, __fdiv_rn(sqrtf(ss) + eps, threshold));
      const float inv = __fdiv_rn(1.0f, over);
      v.x *= inv;
      v.y *= inv;
      v.z *= inv;
      v.w *= inv;
      if (has_post_scale) {
        v.x *= post_scale;
        v.y *= post_scale;
        v.z *= post_scale;
        v.w *= post_scale;
      }
      if (row_scale != nullptr) {
        v.x *= rs;
        v.y *= rs;
        v.z *= rs;
        v.w *= rs;
      }
      if (active4) ro4[lane] = v;
      return;
    }
    float rms_inv = 1.0f;
    if (has_rms_norm) {
      float rms_ss = 0.0f;
      for (int c = lane; c < d4; c += 32) {
        const float4 v = rx4[c];
        rms_ss += (v.x * v.x) + (v.y * v.y) + (v.z * v.z) + (v.w * v.w);
      }
      rms_ss = WarpSum32(rms_ss);
      rms_inv = rsqrtf((rms_ss / static_cast<float>(dim)) + rms_eps);
    }
    float ss = 0.0f;
    for (int c = lane; c < d4; c += 32) {
      float4 v = rx4[c];
      if (has_rms_norm) {
        v.x *= rms_inv;
        v.y *= rms_inv;
        v.z *= rms_inv;
        v.w *= rms_inv;
      }
      if (rw4 != nullptr) {
        const float4 w = rw4[c];
        v.x *= w.x;
        v.y *= w.y;
        v.z *= w.z;
        v.w *= w.w;
      }
      ss += (v.x * v.x) + (v.y * v.y) + (v.z * v.z) + (v.w * v.w);
    }
    ss = WarpSum32(ss);
    const float over = fmaxf(1.0f, __fdiv_rn(sqrtf(ss) + eps, threshold));
    const float inv = __fdiv_rn(1.0f, over);
    for (int c = lane; c < d4; c += 32) {
      float4 v = rx4[c];
      if (has_rms_norm) {
        v.x *= rms_inv;
        v.y *= rms_inv;
        v.z *= rms_inv;
        v.w *= rms_inv;
      }
      if (rw4 != nullptr) {
        const float4 w = rw4[c];
        v.x *= w.x;
        v.y *= w.y;
        v.z *= w.z;
        v.w *= w.w;
      }
      v.x *= inv;
      v.y *= inv;
      v.z *= inv;
      v.w *= inv;
      if (has_post_scale) {
        v.x *= post_scale;
        v.y *= post_scale;
        v.z *= post_scale;
        v.w *= post_scale;
      }
      if (row_scale != nullptr) {
        v.x *= rs;
        v.y *= rs;
        v.z *= rs;
        v.w *= rs;
      }
      ro4[c] = v;
    }
  } else {
    if (dim <= 32) {
      const bool active = lane < dim;
      float v = active ? rx[lane] : 0.0f;
      if (has_rms_norm) {
        float rms_ss = WarpSum32(v * v);
        const float rms_inv = rsqrtf((rms_ss / static_cast<float>(dim)) + rms_eps);
        v *= rms_inv;
      }
      if (rw != nullptr && active) v *= rw[lane];
      float ss = WarpSum32(v * v);
      const float over = fmaxf(1.0f, __fdiv_rn(sqrtf(ss) + eps, threshold));
      const float inv = __fdiv_rn(1.0f, over);
      v *= inv;
      if (has_post_scale) v *= post_scale;
      if (row_scale != nullptr) v *= rs;
      if (active) ro[lane] = v;
      return;
    }
    float rms_inv = 1.0f;
    if (has_rms_norm) {
      float rms_ss = 0.0f;
      for (int c = lane; c < dim; c += 32) {
        const float v = rx[c];
        rms_ss += v * v;
      }
      rms_ss = WarpSum32(rms_ss);
      rms_inv = rsqrtf((rms_ss / static_cast<float>(dim)) + rms_eps);
    }
    float ss = 0.0f;
    for (int c = lane; c < dim; c += 32) {
      float v = rx[c];
      if (has_rms_norm) v *= rms_inv;
      if (rw != nullptr) v *= rw[c];
      ss += v * v;
    }
    ss = WarpSum32(ss);
    const float over = fmaxf(1.0f, __fdiv_rn(sqrtf(ss) + eps, threshold));
    const float inv = __fdiv_rn(1.0f, over);
    for (int c = lane; c < dim; c += 32) {
      float v = rx[c];
      if (has_rms_norm) v *= rms_inv;
      if (rw != nullptr) v *= rw[c];
      v *= inv;
      if (has_post_scale) v *= post_scale;
      if (row_scale != nullptr) v *= rs;
      ro[c] = v;
    }
  }
}

namespace {

void LaunchL2ClipDispatch(cudaStream_t stream, const float* x, float* out, const float* head_weight,
                          const float* row_scale, int dim, std::int64_t rows,
                          std::int64_t weight_rows, std::int64_t heads, float threshold, float eps,
                          float rms_eps, float post_scale, bool has_rms_norm, bool has_post_scale,
                          bool preload_weight) {
  std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(out);
  if (head_weight != nullptr) align_mask |= reinterpret_cast<std::uintptr_t>(head_weight);
  const bool vec4 = ((dim & 3) == 0) && ((align_mask & 15U) == 0U);
  const int d4 = dim >> 2;
  if (vec4 && d4 >= 1 && d4 <= 16) {
    const auto launch_sub = [&]<int kSubWarp>() {
      constexpr unsigned threads = 256U;
      constexpr std::int64_t spb = threads / kSubWarp;
      const dim3 grid(static_cast<unsigned>((rows + spb - 1) / spb));
      const auto params = ggml_cuda_kernel_launch_params(grid, dim3(threads), 0, stream);
      ggml_cuda_kernel_launch(L2ClipSubWarpKernel<kSubWarp>, params, x, out, head_weight, row_scale,
                              dim, rows, weight_rows, heads, threshold, eps, rms_eps, post_scale,
                              has_rms_norm, has_post_scale);
    };
    if (d4 <= 4) {
      launch_sub.template operator()<4>();
      return;
    }
    if (d4 <= 8) {
      launch_sub.template operator()<8>();
      return;
    }
    launch_sub.template operator()<16>();
    return;
  }
  const unsigned threads = rows <= 32 ? 32U : 256U;
  const std::int64_t wpb = static_cast<std::int64_t>(threads >> 5);
  const dim3 grid(static_cast<unsigned>((rows + wpb - 1) / wpb));
  const auto params = ggml_cuda_kernel_launch_params(grid, dim3(threads), 0, stream);
  ggml_cuda_kernel_launch(L2ClipKernel, params, x, out, head_weight, row_scale, dim, rows,
                          weight_rows, heads, threshold, eps, rms_eps, post_scale, has_rms_norm,
                          has_post_scale, preload_weight);
}

}  // namespace

std::expected<void, KernelFailure> RunL2Clip(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckL2Clip(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const int dim = static_cast<int>(x->ne[0]);
    const std::int64_t rows = ggml_nrows(x);
    const float threshold = LlmpOpFloat(node, 0);
    const float eps = LlmpOpFloat(node, 1);
    LaunchL2ClipDispatch(context.stream(), static_cast<const float*>(x->data),
                         static_cast<float*>(node->data), nullptr, nullptr, dim, rows,
                         std::int64_t{0}, std::int64_t{1}, threshold, eps, 0.0f, 1.0f, false, false,
                         false);
  });
}

std::expected<void, KernelFailure> RunFusedL2Clip(LaunchContext& launch,
                                                  std::span<ggml_tensor* const> nodes) {
  std::array<const ggml_tensor*, 5> cnodes{};
  if (nodes.size() > cnodes.size()) return CheckFusedL2Clip({});
  for (std::size_t i = 0; i < nodes.size(); ++i) cnodes[i] = nodes[i];
  const auto cspan = std::span<const ggml_tensor* const>(cnodes.data(), nodes.size());
  if (auto checked = CheckFusedL2Clip(cspan); !checked) return checked;
  auto parsed = ParseFusedL2Clip(cspan);
  if (!parsed) return std::unexpected(parsed.error());
  const FusedL2ClipSpec spec = *parsed;
  auto* out_tensor = nodes.back();
  return launch.Run(base::Bytes(0), [spec, out_tensor](ggml_backend_cuda_context& context) {
    const int dim = static_cast<int>(spec.x->ne[0]);
    const std::int64_t rows = ggml_nrows(spec.x);
    const bool preload_weight = IsStaticWeightTensor(spec.head_weight);
    LaunchL2ClipDispatch(
        context.stream(), static_cast<const float*>(spec.x->data),
        static_cast<float*>(out_tensor->data),
        spec.head_weight != nullptr ? static_cast<const float*>(spec.head_weight->data) : nullptr,
        spec.row_scale != nullptr ? static_cast<const float*>(spec.row_scale->data) : nullptr, dim,
        rows, spec.weight_rows, spec.heads, spec.threshold, spec.eps, spec.rms_eps, spec.post_scale,
        spec.has_rms_norm, spec.has_post_scale, preload_weight);
  });
}

namespace {

struct ShortConvHistPtrs {
  float* ptr[6];
};

__device__ __forceinline__ float* SelectShortConvHist(const ShortConvHistPtrs& hists, int o) {
  if (o == 0) return hists.ptr[0];
  if (o == 1) return hists.ptr[1];
  if (o == 2) return hists.ptr[2];
  if (o == 3) return hists.ptr[3];
  if (o == 4) return hists.ptr[4];
  return hists.ptr[5];
}

constexpr int kShortConvMaxK = 8;
constexpr int kShortConvTileT = 16;

// Decode / short-sequence kernel (n <= 32): one launch computes all owners'
// outputs and updates every owner's history in place with zero race.
// Specialized for kKernel == 4 (zero local-memory stack frame, 128-bit tap
// preload before PDL sync); kKernel == 0 handles arbitrary kernel <= 8.
template <bool kDynamic, bool kResidual, int kKernel>
__global__ void __launch_bounds__(256)
    ShortConvDecodeKernel(const float* x, const float* taps, const float* coeffs,
                          const float* addend, std::int64_t add_stride, ShortConvHistPtrs hists,
                          float* __restrict__ out, int width, int n, int kernel, int heads,
                          int head_dim, float scale, bool preload_taps) {
  ggml_cuda_pdl_lc();
  const int c = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (c >= width) return;
  const int o = static_cast<int>(blockIdx.y);
  const int h = kDynamic ? (c / head_dim) : 0;
  const std::int64_t base_t = static_cast<std::int64_t>(o) * n;

  if constexpr (kKernel == 4) {
    float* hist = SelectShortConvHist(hists, o) + (static_cast<std::int64_t>(c) * 3);
    const bool taps_vec4 = (reinterpret_cast<std::uintptr_t>(taps) & 15U) == 0U;
    if (preload_taps && (threadIdx.x & 7U) == 0U) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(taps + (static_cast<std::int64_t>(c) * 4)));
    }
    ggml_cuda_pdl_sync();
    asm volatile("" : : : "memory");
    float4 w{};
    if (taps_vec4) {
      w = reinterpret_cast<const float4*>(taps)[c];
    } else {
      const float* tap_row = taps + (static_cast<std::int64_t>(c) * 4);
      w = make_float4(tap_row[0], tap_row[1], tap_row[2], tap_row[3]);
    }
    float h0 = hist[0];
    float h1 = hist[1];
    float h2 = hist[2];
    for (int t = 0; t < n; ++t) {
      const std::int64_t gt = base_t + t;
      const float xv = x[(gt * width) + c];
      float sum = 0.0f;
      if constexpr (kDynamic) {
        const float* crow = coeffs + (((gt * heads) + h) * 4);
        sum = fmaf(w.x + crow[3], h0, sum);
        sum = fmaf(w.y + crow[2], h1, sum);
        sum = fmaf(w.z + crow[1], h2, sum);
        sum = fmaf(w.w + crow[0], xv, sum);
      } else {
        sum = fmaf(w.x, h0, sum);
        sum = fmaf(w.y, h1, sum);
        sum = fmaf(w.z, h2, sum);
        sum = fmaf(w.w, xv, sum);
      }
      if constexpr (kResidual) {
        sum += xv;
      }
      float y = __fmul_rn(sum, scale);
      if (addend != nullptr) {
        y = __fadd_rn(y, addend[(gt * add_stride) + c]);
      }
      out[(gt * width) + c] = y;
      h0 = h1;
      h1 = h2;
      h2 = xv;
    }
    hist[0] = h0;
    hist[1] = h1;
    hist[2] = h2;
    return;
  }

  ggml_cuda_pdl_sync();
  const int hist_len = kernel - 1;
  float* hist = SelectShortConvHist(hists, o) + (static_cast<std::int64_t>(c) * hist_len);
  const float* tap_row = taps + (static_cast<std::int64_t>(c) * kernel);

  float w[kShortConvMaxK];
  for (int j = 0; j < kernel; ++j) w[j] = tap_row[j];
  float win[kShortConvMaxK - 1];
  for (int j = 0; j < hist_len; ++j) win[j] = hist[j];

  for (int t = 0; t < n; ++t) {
    const std::int64_t gt = base_t + t;
    const float xv = x[(gt * width) + c];
    float sum = 0.0f;
    if constexpr (kDynamic) {
      const float* crow = coeffs + (((gt * heads) + h) * kernel);
      for (int j = 0; j < hist_len; ++j) {
        sum = fmaf(w[j] + crow[kernel - 1 - j], win[j], sum);
      }
      sum = fmaf(w[hist_len] + crow[0], xv, sum);
    } else {
      for (int j = 0; j < hist_len; ++j) {
        sum = fmaf(w[j], win[j], sum);
      }
      sum = fmaf(w[hist_len], xv, sum);
    }
    if constexpr (kResidual) {
      sum += xv;
    }
    float y = __fmul_rn(sum, scale);
    if (addend != nullptr) {
      y = __fadd_rn(y, addend[(gt * add_stride) + c]);
    }
    out[(gt * width) + c] = y;
    for (int j = 0; j < hist_len - 1; ++j) win[j] = win[j + 1];
    win[hist_len - 1] = xv;
  }
  for (int j = 0; j < hist_len; ++j) hist[j] = win[j];
}

// Prefill kernel (n > 32): tiled in time so all SMs stay saturated; history is
// read-only here and updated afterward by ShortConvHistoryTailKernel.
template <bool kDynamic, bool kResidual, int kKernel>
__global__ void __launch_bounds__(256)
    ShortConvPrefillKernel(const float* x, const float* taps, const float* coeffs,
                           const float* addend, std::int64_t add_stride, ShortConvHistPtrs hists,
                           float* __restrict__ out, int width, int n, int tile_t,
                           int tiles_per_owner, int kernel, int heads, int head_dim, float scale,
                           bool preload_taps) {
  ggml_cuda_pdl_lc();
  const int c = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (c >= width) return;
  const int o = static_cast<int>(blockIdx.y) / tiles_per_owner;
  const int tile = static_cast<int>(blockIdx.y) % tiles_per_owner;
  const int t0 = tile * tile_t;
  const int t1 = min(t0 + tile_t, n);
  const std::int64_t base_t = static_cast<std::int64_t>(o) * n;
  const int h = kDynamic ? (c / head_dim) : 0;

  if constexpr (kKernel == 4) {
    const bool taps_vec4 = (reinterpret_cast<std::uintptr_t>(taps) & 15U) == 0U;
    if (preload_taps && (threadIdx.x & 7U) == 0U) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(taps + (static_cast<std::int64_t>(c) * 4)));
    }
    ggml_cuda_pdl_sync();
    asm volatile("" : : : "memory");
    float4 w{};
    if (taps_vec4) {
      w = reinterpret_cast<const float4*>(taps)[c];
    } else {
      const float* tap_row = taps + (static_cast<std::int64_t>(c) * 4);
      w = make_float4(tap_row[0], tap_row[1], tap_row[2], tap_row[3]);
    }
    const float* hist = SelectShortConvHist(hists, o) + (static_cast<std::int64_t>(c) * 3);
    float h0 = (t0 - 3 < 0) ? hist[3 + t0 - 3] : x[((base_t + t0 - 3) * width) + c];
    float h1 = (t0 - 2 < 0) ? hist[3 + t0 - 2] : x[((base_t + t0 - 2) * width) + c];
    float h2 = (t0 - 1 < 0) ? hist[3 + t0 - 1] : x[((base_t + t0 - 1) * width) + c];
    for (int t = t0; t < t1; ++t) {
      const std::int64_t gt = base_t + t;
      const float xv = x[(gt * width) + c];
      float sum = 0.0f;
      if constexpr (kDynamic) {
        const float* crow = coeffs + (((gt * heads) + h) * 4);
        sum = fmaf(w.x + crow[3], h0, sum);
        sum = fmaf(w.y + crow[2], h1, sum);
        sum = fmaf(w.z + crow[1], h2, sum);
        sum = fmaf(w.w + crow[0], xv, sum);
      } else {
        sum = fmaf(w.x, h0, sum);
        sum = fmaf(w.y, h1, sum);
        sum = fmaf(w.z, h2, sum);
        sum = fmaf(w.w, xv, sum);
      }
      if constexpr (kResidual) {
        sum += xv;
      }
      float y = __fmul_rn(sum, scale);
      if (addend != nullptr) {
        y = __fadd_rn(y, addend[(gt * add_stride) + c]);
      }
      out[(gt * width) + c] = y;
      h0 = h1;
      h1 = h2;
      h2 = xv;
    }
    return;
  }

  ggml_cuda_pdl_sync();
  const int hist_len = kernel - 1;
  const float* hist = SelectShortConvHist(hists, o) + (static_cast<std::int64_t>(c) * hist_len);
  const float* tap_row = taps + (static_cast<std::int64_t>(c) * kernel);

  float w[kShortConvMaxK];
  for (int j = 0; j < kernel; ++j) w[j] = tap_row[j];

  float win[kShortConvMaxK - 1];
  for (int j = 0; j < hist_len; ++j) {
    const int src_t = t0 + j - hist_len;
    win[j] = src_t < 0 ? hist[hist_len + src_t] : x[((base_t + src_t) * width) + c];
  }

  for (int t = t0; t < t1; ++t) {
    const std::int64_t gt = base_t + t;
    const float xv = x[(gt * width) + c];
    float sum = 0.0f;
    if constexpr (kDynamic) {
      const float* crow = coeffs + (((gt * heads) + h) * kernel);
      for (int j = 0; j < hist_len; ++j) {
        sum = fmaf(w[j] + crow[kernel - 1 - j], win[j], sum);
      }
      sum = fmaf(w[hist_len] + crow[0], xv, sum);
    } else {
      for (int j = 0; j < hist_len; ++j) {
        sum = fmaf(w[j], win[j], sum);
      }
      sum = fmaf(w[hist_len], xv, sum);
    }
    if constexpr (kResidual) {
      sum += xv;
    }
    float y = __fmul_rn(sum, scale);
    if (addend != nullptr) {
      y = __fadd_rn(y, addend[(gt * add_stride) + c]);
    }
    out[(gt * width) + c] = y;
    for (int j = 0; j < hist_len - 1; ++j) win[j] = win[j + 1];
    win[hist_len - 1] = xv;
  }
}

// Vectorized float4 prefill kernel (kKernel == 4, width % 4 == 0, 16B aligned):
// 4 channels per thread with LDG.128/STG.128 and 1 shared float4 coeffs load per
// 4 channels (all 4 share the same head when head_dim % 4 == 0).
template <bool kDynamic, bool kResidual>
__global__ void __launch_bounds__(256)
    ShortConvPrefillVec4Kernel(const float* x, const float* taps, const float* coeffs,
                               const float* addend, std::int64_t add_stride,
                               ShortConvHistPtrs hists, float* __restrict__ out, int width, int n,
                               int tile_t, int tiles_per_owner, int heads, int head_dim,
                               float scale, bool preload_taps) {
  const int w4 = width >> 2;
  const int c4 = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (c4 >= w4) return;
  const int c0 = c4 << 2;
  const int o = static_cast<int>(blockIdx.y) / tiles_per_owner;
  const int tile = static_cast<int>(blockIdx.y) % tiles_per_owner;
  const int t0 = tile * tile_t;
  const int t1 = min(t0 + tile_t, n);
  const std::int64_t base_t = static_cast<std::int64_t>(o) * n;
  const int h = kDynamic ? (c0 / head_dim) : 0;

  if (preload_taps && (threadIdx.x & 1U) == 0U) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const float4*>(taps) + c0));
  }
  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");

  const auto* taps4 = reinterpret_cast<const float4*>(taps);
  const float4 w0 = taps4[c0 + 0];
  const float4 w1 = taps4[c0 + 1];
  const float4 w2 = taps4[c0 + 2];
  const float4 w3 = taps4[c0 + 3];

  const auto* x4 = reinterpret_cast<const float4*>(x);
  auto* out4 = reinterpret_cast<float4*>(out);
  const auto* add4 = reinterpret_cast<const float4*>(addend);
  const std::int64_t add_stride4 = add_stride >> 2;
  const auto* coeffs4 = reinterpret_cast<const float4*>(coeffs);

  float4 h0{};
  float4 h1{};
  float4 h2{};
  if (t0 == 0) {
    const float* hist = SelectShortConvHist(hists, o) + (static_cast<std::int64_t>(c0) * 3);
    if ((reinterpret_cast<std::uintptr_t>(hist) & 15U) == 0U) {
      const auto* q = reinterpret_cast<const float4*>(hist);
      const float4 q0 = q[0];
      const float4 q1 = q[1];
      const float4 q2 = q[2];
      h0 = make_float4(q0.x, q0.w, q1.z, q2.y);
      h1 = make_float4(q0.y, q1.x, q1.w, q2.z);
      h2 = make_float4(q0.z, q1.y, q2.x, q2.w);
    } else {
      h0 = make_float4(hist[0], hist[3], hist[6], hist[9]);
      h1 = make_float4(hist[1], hist[4], hist[7], hist[10]);
      h2 = make_float4(hist[2], hist[5], hist[8], hist[11]);
    }
  } else {
    h0 = x4[((base_t + t0 - 3) * w4) + c4];
    h1 = x4[((base_t + t0 - 2) * w4) + c4];
    h2 = x4[((base_t + t0 - 1) * w4) + c4];
  }
  // Trigger programmatic launch completion AFTER reading history so
  // ShortConvHistoryTailKernel can never overwrite `hist` before tile 0 reads it.
  ggml_cuda_pdl_lc();

  for (int t = t0; t < t1; ++t) {
    const std::int64_t gt = base_t + t;
    const float4 xv = x4[(gt * w4) + c4];
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    if constexpr (kDynamic) {
      const float4 cr = coeffs4[(gt * heads) + h];
      s0 = fmaf(w0.x + cr.w, h0.x, s0);
      s0 = fmaf(w0.y + cr.z, h1.x, s0);
      s0 = fmaf(w0.z + cr.y, h2.x, s0);
      s0 = fmaf(w0.w + cr.x, xv.x, s0);

      s1 = fmaf(w1.x + cr.w, h0.y, s1);
      s1 = fmaf(w1.y + cr.z, h1.y, s1);
      s1 = fmaf(w1.z + cr.y, h2.y, s1);
      s1 = fmaf(w1.w + cr.x, xv.y, s1);

      s2 = fmaf(w2.x + cr.w, h0.z, s2);
      s2 = fmaf(w2.y + cr.z, h1.z, s2);
      s2 = fmaf(w2.z + cr.y, h2.z, s2);
      s2 = fmaf(w2.w + cr.x, xv.z, s2);

      s3 = fmaf(w3.x + cr.w, h0.w, s3);
      s3 = fmaf(w3.y + cr.z, h1.w, s3);
      s3 = fmaf(w3.z + cr.y, h2.w, s3);
      s3 = fmaf(w3.w + cr.x, xv.w, s3);
    } else {
      s0 = fmaf(w0.x, h0.x, s0);
      s0 = fmaf(w0.y, h1.x, s0);
      s0 = fmaf(w0.z, h2.x, s0);
      s0 = fmaf(w0.w, xv.x, s0);

      s1 = fmaf(w1.x, h0.y, s1);
      s1 = fmaf(w1.y, h1.y, s1);
      s1 = fmaf(w1.z, h2.y, s1);
      s1 = fmaf(w1.w, xv.y, s1);

      s2 = fmaf(w2.x, h0.z, s2);
      s2 = fmaf(w2.y, h1.z, s2);
      s2 = fmaf(w2.z, h2.z, s2);
      s2 = fmaf(w2.w, xv.z, s2);

      s3 = fmaf(w3.x, h0.w, s3);
      s3 = fmaf(w3.y, h1.w, s3);
      s3 = fmaf(w3.z, h2.w, s3);
      s3 = fmaf(w3.w, xv.w, s3);
    }
    if constexpr (kResidual) {
      s0 += xv.x;
      s1 += xv.y;
      s2 += xv.z;
      s3 += xv.w;
    }
    float4 y = make_float4(__fmul_rn(s0, scale), __fmul_rn(s1, scale), __fmul_rn(s2, scale),
                           __fmul_rn(s3, scale));
    if (add4 != nullptr) {
      const float4 av = add4[(gt * add_stride4) + c4];
      y.x = __fadd_rn(y.x, av.x);
      y.y = __fadd_rn(y.y, av.y);
      y.z = __fadd_rn(y.z, av.z);
      y.w = __fadd_rn(y.w, av.w);
    }
    out4[(gt * w4) + c4] = y;
    h0 = h1;
    h1 = h2;
    h2 = xv;
  }
}

__global__ void __launch_bounds__(256)
    ShortConvHistoryTailVec4Kernel(const float* x, ShortConvHistPtrs hists, int width, int n) {
  ggml_cuda_pdl_lc();
  const int w4 = width >> 2;
  const int c4 = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (c4 >= w4) return;
  const int o = static_cast<int>(blockIdx.y);
  float* hist = SelectShortConvHist(hists, o) + (static_cast<std::int64_t>(c4) * 12);
  const std::int64_t base_t = (static_cast<std::int64_t>(o) * n) + (n - 3);
  ggml_cuda_pdl_sync();
  const auto* x4 = reinterpret_cast<const float4*>(x);
  const float4 x0 = x4[((base_t + 0) * w4) + c4];
  const float4 x1 = x4[((base_t + 1) * w4) + c4];
  const float4 x2 = x4[((base_t + 2) * w4) + c4];
  if ((reinterpret_cast<std::uintptr_t>(hist) & 15U) == 0U) {
    auto* h4 = reinterpret_cast<float4*>(hist);
    h4[0] = make_float4(x0.x, x1.x, x2.x, x0.y);
    h4[1] = make_float4(x1.y, x2.y, x0.z, x1.z);
    h4[2] = make_float4(x2.z, x0.w, x1.w, x2.w);
  } else {
    hist[0] = x0.x;
    hist[1] = x1.x;
    hist[2] = x2.x;
    hist[3] = x0.y;
    hist[4] = x1.y;
    hist[5] = x2.y;
    hist[6] = x0.z;
    hist[7] = x1.z;
    hist[8] = x2.z;
    hist[9] = x0.w;
    hist[10] = x1.w;
    hist[11] = x2.w;
  }
}

__global__ void __launch_bounds__(256)
    ShortConvHistoryTailKernel(const float* x, ShortConvHistPtrs hists, int width, int n,
                               int hist_len) {
  ggml_cuda_pdl_lc();
  const int c = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (c >= width) return;
  const int o = static_cast<int>(blockIdx.y);
  float* hist = SelectShortConvHist(hists, o) + (static_cast<std::int64_t>(c) * hist_len);
  const std::int64_t base_t = (static_cast<std::int64_t>(o) * n) + (n - hist_len);
  ggml_cuda_pdl_sync();
  for (int j = 0; j < hist_len; ++j) {
    hist[j] = x[((base_t + j) * width) + c];
  }
}

__global__ void DynamicConvKernel(const float* __restrict__ v, const float* __restrict__ d,
                                  const float* __restrict__ base, float* __restrict__ dst,
                                  int width, int rows, int side, int taps, int group,
                                  int seg_rows) {
  const int idx =
      static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int total = width * rows;
  if (idx >= total) return;
  const int c = idx % width;
  const int r = idx / width;
  const int local_r = r % seg_rows;
  const int groups = width / group;
  const int g = c / group;
  const int coefs = 2 * taps * groups;
  const float* d_row = d + (static_cast<std::int64_t>(r) * coefs);
  float acc = 0.0f;
  for (int t = 0; t < taps && t <= local_r; ++t) {
    const int at = (side * taps) + t;
    const float k = base[(static_cast<std::int64_t>(at) * width) + c] + d_row[(at * groups) + g];
    const float term = k * v[(static_cast<std::int64_t>(r - t) * width) + c];
    acc = (t == 0) ? term : (acc + term);
  }
  dst[idx] = acc;
}

}  // namespace

std::expected<void, KernelFailure> RunDynamicConv(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckDynamicConv(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* v = node->src[0];
    const ggml_tensor* d = node->src[1];
    const ggml_tensor* base = node->src[2];
    const int width = static_cast<int>(v->ne[0]);
    const int rows = static_cast<int>(v->ne[1]);
    const int side = LlmpOpInt(node, 0);
    const int taps = LlmpOpInt(node, 1);
    const int group = LlmpOpInt(node, 2);
    const int seg_rows = LlmpOpInt(node, 3);
    const int total = width * rows;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    DynamicConvKernel<<<blocks, 256, 0, context.stream()>>>(
        static_cast<const float*>(v->data), static_cast<const float*>(d->data),
        static_cast<const float*>(base->data), static_cast<float*>(node->data), width, rows, side,
        taps, group, seg_rows);
  });
}

std::expected<void, KernelFailure> RunShortConv(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckShortConv(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* taps = node->src[1];
    const float scale = LlmpOpFloat(node, 0);
    const int owners = LlmpOpInt(node, 1);
    const int dynamic_heads = LlmpOpInt(node, 2);
    const bool residual = LlmpOpInt(node, 3) != 0;
    const bool has_addend = LlmpOpInt(node, 4) != 0;
    const int width = static_cast<int>(x->ne[0]);
    const int n = static_cast<int>(x->ne[1] / owners);
    const int kernel = static_cast<int>(taps->ne[0]);
    const int head_dim = dynamic_heads > 0 ? (width / dynamic_heads) : 0;
    const float* coeffs =
        dynamic_heads > 0 ? static_cast<const float*>(node->src[2 + owners]->data) : nullptr;
    const ggml_tensor* addend_t =
        has_addend ? node->src[2 + owners + (dynamic_heads > 0 ? 1 : 0)] : nullptr;
    const float* addend = addend_t != nullptr ? static_cast<const float*>(addend_t->data) : nullptr;
    const std::int64_t add_stride =
        addend_t != nullptr ? static_cast<std::int64_t>(addend_t->nb[1] / sizeof(float)) : 0;
    ShortConvHistPtrs hists{};
    for (int o = 0; o < owners; ++o) {
      hists.ptr[o] = static_cast<float*>(node->src[2 + o]->data);
    }
    const auto c_blocks = static_cast<unsigned>((width + 255) / 256);
    const bool preload_taps = IsStaticWeightTensor(taps);
    cudaStream_t stream = context.stream();
    const auto launch_pair = [&]<bool kDyn, bool kRes, int kK>() {
      if (n <= 32) {
        const auto lp = ggml_cuda_kernel_launch_params(
            dim3(c_blocks, static_cast<unsigned>(owners)), dim3(256), 0, stream);
        ggml_cuda_kernel_launch(ShortConvDecodeKernel<kDyn, kRes, kK>, lp,
                                static_cast<const float*>(x->data),
                                static_cast<const float*>(taps->data), coeffs, addend, add_stride,
                                hists, static_cast<float*>(node->data), width, n, kernel,
                                dynamic_heads, head_dim, scale, preload_taps);
      } else {
        const int tile_t = n >= 512 ? 128 : (n >= 256 ? 64 : kShortConvTileT);
        const int tiles = (n + tile_t - 1) / tile_t;
        const bool vec4_prefill =
            (kK == 4) && ((width & 3) == 0) && (!kDyn || ((head_dim & 3) == 0)) &&
            ((reinterpret_cast<std::uintptr_t>(x->data) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(taps->data) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(node->data) & 15U) == 0U) &&
            (!kDyn || ((reinterpret_cast<std::uintptr_t>(coeffs) & 15U) == 0U)) &&
            (addend == nullptr ||
             (((add_stride & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(addend) & 15U) == 0U)));
        if (vec4_prefill) {
          const int w4 = width >> 2;
          const auto c4_blocks = static_cast<unsigned>((w4 + 255) / 256);
          const auto lp = ggml_cuda_kernel_launch_params(
              dim3(c4_blocks, static_cast<unsigned>(tiles * owners)), dim3(256), 0, stream);
          ggml_cuda_kernel_launch(ShortConvPrefillVec4Kernel<kDyn, kRes>, lp,
                                  static_cast<const float*>(x->data),
                                  static_cast<const float*>(taps->data), coeffs, addend, add_stride,
                                  hists, static_cast<float*>(node->data), width, n, tile_t, tiles,
                                  dynamic_heads, head_dim, scale, preload_taps);
          const auto tail_lp = ggml_cuda_kernel_launch_params(
              dim3(c4_blocks, static_cast<unsigned>(owners)), dim3(256), 0, stream);
          ggml_cuda_kernel_launch(ShortConvHistoryTailVec4Kernel, tail_lp,
                                  static_cast<const float*>(x->data), hists, width, n);
        } else {
          const auto lp = ggml_cuda_kernel_launch_params(
              dim3(c_blocks, static_cast<unsigned>(tiles * owners)), dim3(256), 0, stream);
          ggml_cuda_kernel_launch(ShortConvPrefillKernel<kDyn, kRes, kK>, lp,
                                  static_cast<const float*>(x->data),
                                  static_cast<const float*>(taps->data), coeffs, addend, add_stride,
                                  hists, static_cast<float*>(node->data), width, n, tile_t, tiles,
                                  kernel, dynamic_heads, head_dim, scale, preload_taps);
          const auto tail_lp = ggml_cuda_kernel_launch_params(
              dim3(c_blocks, static_cast<unsigned>(owners)), dim3(256), 0, stream);
          ggml_cuda_kernel_launch(ShortConvHistoryTailKernel, tail_lp,
                                  static_cast<const float*>(x->data), hists, width, n, kernel - 1);
        }
      }
    };
    const auto dispatch_k = [&]<bool kDyn, bool kRes>() {
      if (kernel == 4) {
        launch_pair.template operator()<kDyn, kRes, 4>();
      } else {
        launch_pair.template operator()<kDyn, kRes, 0>();
      }
    };
    if (dynamic_heads > 0) {
      if (residual) {
        dispatch_k.template operator()<true, true>();
      } else {
        dispatch_k.template operator()<true, false>();
      }
    } else {
      if (residual) {
        dispatch_k.template operator()<false, true>();
      } else {
        dispatch_k.template operator()<false, false>();
      }
    }
  });
}

namespace {

// Decode / verify / short-sequence kernel (n <= 32): one launch computes all
// owners' gated short-conv outputs (bx = B * x, y = C * conv1d(bx)) and either
// updates histories in place (!kSaveBx) or writes bx to plane 1 (kSaveBx) with
// histories read-only for speculative kCommit. Specialized for kKernel == 3
// (LFM2 l_cache = 3, zero local-memory stack frame).
template <bool kSaveBx, int kKernel>
__global__ void __launch_bounds__(256)
    GatedShortConvDecodeKernel(const float* bcx, const float* taps, ShortConvHistPtrs hists,
                               float* __restrict__ out_y, float* __restrict__ out_bx, int width,
                               int n, int kernel, bool preload_taps) {
  ggml_cuda_pdl_lc();
  const int c = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (c >= width) return;
  const int o = static_cast<int>(blockIdx.y);
  const std::int64_t base_t = static_cast<std::int64_t>(o) * n;
  const std::int64_t stride3 = static_cast<std::int64_t>(width) * 3;

  if constexpr (kKernel == 3) {
    float* hist = SelectShortConvHist(hists, o) + (static_cast<std::int64_t>(c) * 2);
    const float* tap_row = taps + (static_cast<std::int64_t>(c) * 3);
    if (preload_taps && (threadIdx.x & 7U) == 0U) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(tap_row));
    }
    ggml_cuda_pdl_sync();
    asm volatile("" : : : "memory");
    const float w0 = tap_row[0];
    const float w1 = tap_row[1];
    const float w2 = tap_row[2];
    float h0 = hist[0];
    float h1 = hist[1];
    for (int t = 0; t < n; ++t) {
      const std::int64_t gt = base_t + t;
      const float* row = bcx + (gt * stride3);
      const float b = row[c];
      const float cg = row[width + c];
      const float xv = row[(2 * width) + c];
      const float bx = __fmul_rn(b, xv);
      if constexpr (kSaveBx) {
        out_bx[(gt * width) + c] = bx;
      }
      float sum = fmaf(w0, h0, 0.0f);
      sum = fmaf(w1, h1, sum);
      sum = fmaf(w2, bx, sum);
      out_y[(gt * width) + c] = __fmul_rn(cg, sum);
      h0 = h1;
      h1 = bx;
    }
    if constexpr (!kSaveBx) {
      hist[0] = h0;
      hist[1] = h1;
    }
    return;
  }

  ggml_cuda_pdl_sync();
  const int hist_len = kernel - 1;
  float* hist = SelectShortConvHist(hists, o) + (static_cast<std::int64_t>(c) * hist_len);
  const float* tap_row = taps + (static_cast<std::int64_t>(c) * kernel);

  float w[kShortConvMaxK];
  for (int j = 0; j < kernel; ++j) w[j] = tap_row[j];
  float win[kShortConvMaxK - 1];
  for (int j = 0; j < hist_len; ++j) win[j] = hist[j];

  for (int t = 0; t < n; ++t) {
    const std::int64_t gt = base_t + t;
    const float* row = bcx + (gt * stride3);
    const float b = row[c];
    const float cg = row[width + c];
    const float xv = row[(2 * width) + c];
    const float bx = __fmul_rn(b, xv);
    if constexpr (kSaveBx) {
      out_bx[(gt * width) + c] = bx;
    }
    float sum = 0.0f;
    for (int j = 0; j < hist_len; ++j) {
      sum = fmaf(w[j], win[j], sum);
    }
    sum = fmaf(w[hist_len], bx, sum);
    out_y[(gt * width) + c] = __fmul_rn(cg, sum);
    for (int j = 0; j < hist_len - 1; ++j) win[j] = win[j + 1];
    win[hist_len - 1] = bx;
  }
  if constexpr (!kSaveBx) {
    for (int j = 0; j < hist_len; ++j) hist[j] = win[j];
  }
}

// Prefill / long-verify kernel (n > 32): tiled in time so all SMs stay
// saturated; history is read-only here and (when !kSaveBx) updated afterward by
// GatedShortConvHistoryTailKernel.
template <bool kSaveBx, int kKernel>
__global__ void __launch_bounds__(256)
    GatedShortConvPrefillKernel(const float* bcx, const float* taps, ShortConvHistPtrs hists,
                                float* __restrict__ out_y, float* __restrict__ out_bx, int width,
                                int n, int tile_t, int tiles_per_owner, int kernel,
                                bool preload_taps) {
  ggml_cuda_pdl_lc();
  const int c = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (c >= width) return;
  const int o = static_cast<int>(blockIdx.y) / tiles_per_owner;
  const int tile = static_cast<int>(blockIdx.y) % tiles_per_owner;
  const int t0 = tile * tile_t;
  const int t1 = min(t0 + tile_t, n);
  const std::int64_t base_t = static_cast<std::int64_t>(o) * n;
  const std::int64_t stride3 = static_cast<std::int64_t>(width) * 3;

  if constexpr (kKernel == 3) {
    const float* tap_row = taps + (static_cast<std::int64_t>(c) * 3);
    if (preload_taps && (threadIdx.x & 7U) == 0U) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(tap_row));
    }
    ggml_cuda_pdl_sync();
    asm volatile("" : : : "memory");
    const float w0 = tap_row[0];
    const float w1 = tap_row[1];
    const float w2 = tap_row[2];
    const float* hist = SelectShortConvHist(hists, o) + (static_cast<std::int64_t>(c) * 2);
    const auto load_bx = [&](int t_idx) -> float {
      if (t_idx < 0) return hist[t_idx + 2];
      const float* prev = bcx + ((base_t + t_idx) * stride3);
      return __fmul_rn(prev[c], prev[(2 * width) + c]);
    };
    float h0 = load_bx(t0 - 2);
    float h1 = load_bx(t0 - 1);
    for (int t = t0; t < t1; ++t) {
      const std::int64_t gt = base_t + t;
      const float* row = bcx + (gt * stride3);
      const float b = row[c];
      const float cg = row[width + c];
      const float xv = row[(2 * width) + c];
      const float bx = __fmul_rn(b, xv);
      if constexpr (kSaveBx) {
        out_bx[(gt * width) + c] = bx;
      }
      float sum = fmaf(w0, h0, 0.0f);
      sum = fmaf(w1, h1, sum);
      sum = fmaf(w2, bx, sum);
      out_y[(gt * width) + c] = __fmul_rn(cg, sum);
      h0 = h1;
      h1 = bx;
    }
    return;
  }

  ggml_cuda_pdl_sync();
  const int hist_len = kernel - 1;
  const float* hist = SelectShortConvHist(hists, o) + (static_cast<std::int64_t>(c) * hist_len);
  const float* tap_row = taps + (static_cast<std::int64_t>(c) * kernel);

  float w[kShortConvMaxK];
  for (int j = 0; j < kernel; ++j) w[j] = tap_row[j];
  float win[kShortConvMaxK - 1];
  for (int j = 0; j < hist_len; ++j) {
    const int src_t = t0 - hist_len + j;
    if (src_t < 0) {
      win[j] = hist[src_t + hist_len];
    } else {
      const float* prev = bcx + ((base_t + src_t) * stride3);
      win[j] = __fmul_rn(prev[c], prev[(2 * width) + c]);
    }
  }

  for (int t = t0; t < t1; ++t) {
    const std::int64_t gt = base_t + t;
    const float* row = bcx + (gt * stride3);
    const float b = row[c];
    const float cg = row[width + c];
    const float xv = row[(2 * width) + c];
    const float bx = __fmul_rn(b, xv);
    if constexpr (kSaveBx) {
      out_bx[(gt * width) + c] = bx;
    }
    float sum = 0.0f;
    for (int j = 0; j < hist_len; ++j) {
      sum = fmaf(w[j], win[j], sum);
    }
    sum = fmaf(w[hist_len], bx, sum);
    out_y[(gt * width) + c] = __fmul_rn(cg, sum);
    for (int j = 0; j < hist_len - 1; ++j) win[j] = win[j + 1];
    win[hist_len - 1] = bx;
  }
}

__global__ void __launch_bounds__(256)
    GatedShortConvHistoryTailKernel(const float* bcx, ShortConvHistPtrs hists, int width, int n,
                                    int hist_len) {
  ggml_cuda_pdl_lc();
  const int c = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (c >= width) return;
  const int o = static_cast<int>(blockIdx.y);
  const std::int64_t base_t = static_cast<std::int64_t>(o) * n;
  const std::int64_t stride3 = static_cast<std::int64_t>(width) * 3;
  float* hist = SelectShortConvHist(hists, o) + (static_cast<std::int64_t>(c) * hist_len);
  ggml_cuda_pdl_sync();
  for (int j = 0; j < hist_len; ++j) {
    const int src_t = n - hist_len + j;
    const float* row = bcx + ((base_t + src_t) * stride3);
    hist[j] = __fmul_rn(row[c], row[(2 * width) + c]);
  }
}

}  // namespace

std::expected<void, KernelFailure> RunGatedShortConv(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGatedShortConv(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* bcx = node->src[0];
    const ggml_tensor* taps = node->src[1];
    const int owners = LlmpOpInt(node, 0);
    const bool save_bx = LlmpOpInt(node, 1) != 0;
    const int width = static_cast<int>(taps->ne[1]);
    const int total = static_cast<int>(bcx->ne[1]);
    const int n = total / owners;
    const int kernel = static_cast<int>(taps->ne[0]);
    ShortConvHistPtrs hists{};
    for (int o = 0; o < owners; ++o) {
      hists.ptr[o] = static_cast<float*>(node->src[2 + o]->data);
    }
    float* out_y = static_cast<float*>(node->data);
    float* out_bx = save_bx ? (out_y + (static_cast<std::int64_t>(width) * total)) : nullptr;
    const auto c_blocks = static_cast<unsigned>((width + 255) / 256);
    const bool preload_taps = IsStaticWeightTensor(taps);
    cudaStream_t stream = context.stream();
    const auto launch_pair = [&]<bool kSave, int kK>() {
      if (n <= 32) {
        const auto lp = ggml_cuda_kernel_launch_params(
            dim3(c_blocks, static_cast<unsigned>(owners)), dim3(256), 0, stream);
        ggml_cuda_kernel_launch(GatedShortConvDecodeKernel<kSave, kK>, lp,
                                static_cast<const float*>(bcx->data),
                                static_cast<const float*>(taps->data), hists, out_y, out_bx, width,
                                n, kernel, preload_taps);
      } else {
        const int tile_t = n >= 512 ? 128 : (n >= 256 ? 64 : kShortConvTileT);
        const int tiles = (n + tile_t - 1) / tile_t;
        const auto lp = ggml_cuda_kernel_launch_params(
            dim3(c_blocks, static_cast<unsigned>(tiles * owners)), dim3(256), 0, stream);
        ggml_cuda_kernel_launch(GatedShortConvPrefillKernel<kSave, kK>, lp,
                                static_cast<const float*>(bcx->data),
                                static_cast<const float*>(taps->data), hists, out_y, out_bx, width,
                                n, tile_t, tiles, kernel, preload_taps);
        if constexpr (!kSave) {
          const auto tail_lp = ggml_cuda_kernel_launch_params(
              dim3(c_blocks, static_cast<unsigned>(owners)), dim3(256), 0, stream);
          ggml_cuda_kernel_launch(GatedShortConvHistoryTailKernel, tail_lp,
                                  static_cast<const float*>(bcx->data), hists, width, n,
                                  kernel - 1);
        }
      }
    };
    const auto dispatch_k = [&]<bool kSave>() {
      if (kernel == 3) {
        launch_pair.template operator()<kSave, 3>();
      } else {
        launch_pair.template operator()<kSave, 0>();
      }
    };
    if (save_bx) {
      dispatch_k.template operator()<true>();
    } else {
      dispatch_k.template operator()<false>();
    }
  });
}

namespace {

struct ShortConvPrepSideArgs {
  const float* x = nullptr;
  const float* taps = nullptr;
  const float* coeffs = nullptr;
  float* hists[kShortConvKvPrepMaxOwners] = {};
  void* caches[kShortConvKvPrepMaxOwners] = {};
  const void* ids[kShortConvKvPrepMaxOwners] = {};
  std::int64_t cache_stride[kShortConvKvPrepMaxOwners] = {};
  std::int64_t cache_rows[kShortConvKvPrepMaxOwners] = {};
  int width = 0;
  int n = 0;
  int owners = 0;
  int kernel = 0;
  int heads = 0;
  int head_dim = 0;
  float scale = 1.0f;
  float post_eps = 0.0f;
  float post_threshold = 0.0f;
  std::uint8_t post_kind = 0;
  bool dynamic = false;
  bool residual = false;
  bool dst_f32 = false;
  bool ids_i32 = false;
  bool preload_taps = false;
};

struct ShortConvPrepArgs {
  ShortConvPrepSideArgs side[kShortConvKvPrepMaxSides];
};

static_assert(sizeof(ShortConvPrepArgs) <= 4096);

__device__ __forceinline__ float ComputeShortConv4(float xv, float4 w, float h0, float h1, float h2,
                                                   float c0, float c1, float c2, float c3,
                                                   bool dynamic, bool residual, float scale) {
  float sum = 0.0f;
  if (dynamic) {
    sum = fmaf(w.x + c3, h0, sum);
    sum = fmaf(w.y + c2, h1, sum);
    sum = fmaf(w.z + c1, h2, sum);
    sum = fmaf(w.w + c0, xv, sum);
  } else {
    sum = fmaf(w.x, h0, sum);
    sum = fmaf(w.y, h1, sum);
    sum = fmaf(w.z, h2, sum);
    sum = fmaf(w.w, xv, sum);
  }
  if (residual) sum += xv;
  return __fmul_rn(sum, scale);
}

__device__ __forceinline__ float PostOpScale(float ss, int head_dim, std::uint8_t post_kind,
                                             float post_eps, float post_threshold) {
  if (post_kind == static_cast<std::uint8_t>(ShortConvPostKind::kL2Clip)) {
    const float over = fmaxf(1.0f, __fdiv_rn(sqrtf(ss) + post_eps, post_threshold));
    return __fdiv_rn(1.0f, over);
  }
  if (post_kind == static_cast<std::uint8_t>(ShortConvPostKind::kRmsNorm)) {
    return rsqrtf((ss / static_cast<float>(head_dim)) + post_eps);
  }
  return 1.0f;
}

__global__ void __launch_bounds__(32)
    ShortConvKvPrepKernel(const __grid_constant__ ShortConvPrepArgs args) {
  ggml_cuda_pdl_lc();
  const ShortConvPrepSideArgs& s = args.side[blockIdx.y];
  const int oh = static_cast<int>(blockIdx.x);
  if (oh >= s.owners * s.heads) {
    return;
  }
  const int o = oh / s.heads;
  const int h = oh - (o * s.heads);
  const int lane = static_cast<int>(threadIdx.x);
  const std::int64_t base_t = static_cast<std::int64_t>(o) * s.n;

  const bool fast_128_k4 =
      s.head_dim == 128 && s.kernel == 4 && ((reinterpret_cast<std::uintptr_t>(s.x) & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(s.taps) & 15U) == 0U) && (s.cache_stride[o] % 4 == 0) &&
      ((reinterpret_cast<std::uintptr_t>(s.caches[o]) & (s.dst_f32 ? 15U : 7U)) == 0U);

  const int c_base = (h * 128) + (lane * 4);
  if (fast_128_k4 && s.preload_taps && (lane & 1) == 0) {
    const float4* taps4 = reinterpret_cast<const float4*>(s.taps) + c_base;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(taps4));
  }
  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");

  if (fast_128_k4) {
    float* hptr = s.hists[o] + (static_cast<std::int64_t>(c_base) * 3);
    const float4* taps4 = reinterpret_cast<const float4*>(s.taps) + c_base;
    const float4 w0 = taps4[0];
    const float4 w1 = taps4[1];
    const float4 w2 = taps4[2];
    const float4 w3 = taps4[3];
    const bool hist_vec4 = (reinterpret_cast<std::uintptr_t>(s.hists[o]) & 15U) == 0U;
    float h0_0, h0_1, h0_2, h1_0, h1_1, h1_2, h2_0, h2_1, h2_2, h3_0, h3_1, h3_2;
    if (hist_vec4) {
      const auto* h4 = reinterpret_cast<const float4*>(hptr);
      const float4 ha = h4[0];
      const float4 hb = h4[1];
      const float4 hc = h4[2];
      h0_0 = ha.x;
      h0_1 = ha.y;
      h0_2 = ha.z;
      h1_0 = ha.w;
      h1_1 = hb.x;
      h1_2 = hb.y;
      h2_0 = hb.z;
      h2_1 = hb.w;
      h2_2 = hc.x;
      h3_0 = hc.y;
      h3_1 = hc.z;
      h3_2 = hc.w;
    } else {
      h0_0 = hptr[0];
      h0_1 = hptr[1];
      h0_2 = hptr[2];
      h1_0 = hptr[3];
      h1_1 = hptr[4];
      h1_2 = hptr[5];
      h2_0 = hptr[6];
      h2_1 = hptr[7];
      h2_2 = hptr[8];
      h3_0 = hptr[9];
      h3_1 = hptr[10];
      h3_2 = hptr[11];
    }
    const bool coeffs_vec4 =
        s.dynamic && ((reinterpret_cast<std::uintptr_t>(s.coeffs) & 15U) == 0U);

    for (int t = 0; t < s.n; ++t) {
      const std::int64_t gt = base_t + t;
      const float4 xv = reinterpret_cast<const float4*>(s.x + (gt * s.width) + (h * 128))[lane];
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      if (s.dynamic) {
        const float* crow = s.coeffs + (((gt * s.heads) + h) * 4);
        if (coeffs_vec4) {
          const float4 cv = *reinterpret_cast<const float4*>(crow);
          c0 = cv.x;
          c1 = cv.y;
          c2 = cv.z;
          c3 = cv.w;
        } else {
          c0 = crow[0];
          c1 = crow[1];
          c2 = crow[2];
          c3 = crow[3];
        }
      }
      float y0 = ComputeShortConv4(xv.x, w0, h0_0, h0_1, h0_2, c0, c1, c2, c3, s.dynamic,
                                   s.residual, s.scale);
      float y1 = ComputeShortConv4(xv.y, w1, h1_0, h1_1, h1_2, c0, c1, c2, c3, s.dynamic,
                                   s.residual, s.scale);
      float y2 = ComputeShortConv4(xv.z, w2, h2_0, h2_1, h2_2, c0, c1, c2, c3, s.dynamic,
                                   s.residual, s.scale);
      float y3 = ComputeShortConv4(xv.w, w3, h3_0, h3_1, h3_2, c0, c1, c2, c3, s.dynamic,
                                   s.residual, s.scale);
      h0_0 = h0_1;
      h0_1 = h0_2;
      h0_2 = xv.x;
      h1_0 = h1_1;
      h1_1 = h1_2;
      h1_2 = xv.y;
      h2_0 = h2_1;
      h2_1 = h2_2;
      h2_2 = xv.z;
      h3_0 = h3_1;
      h3_1 = h3_2;
      h3_2 = xv.w;

      if (s.post_kind != static_cast<std::uint8_t>(ShortConvPostKind::kNone)) {
        const float ss = WarpSum32((y0 * y0) + (y1 * y1) + (y2 * y2) + (y3 * y3));
        const float inv = PostOpScale(ss, 128, s.post_kind, s.post_eps, s.post_threshold);
        y0 *= inv;
        y1 *= inv;
        y2 *= inv;
        y3 *= inv;
      }

      const std::int64_t dst_row =
          s.ids_i32 ? static_cast<std::int64_t>(static_cast<const std::int32_t*>(s.ids[o])[t])
                    : static_cast<const std::int64_t*>(s.ids[o])[t];
      if (dst_row >= 0 && dst_row < s.cache_rows[o]) {
        if (s.dst_f32) {
          float* dst = static_cast<float*>(s.caches[o]) + (dst_row * s.cache_stride[o]) + (h * 128);
          reinterpret_cast<float4*>(dst)[lane] = make_float4(y0, y1, y2, y3);
        } else {
          half* dst = static_cast<half*>(s.caches[o]) + (dst_row * s.cache_stride[o]) + (h * 128);
          const half2 h01 = make_half2(ggml_cuda_cast<half>(y0), ggml_cuda_cast<half>(y1));
          const half2 h23 = make_half2(ggml_cuda_cast<half>(y2), ggml_cuda_cast<half>(y3));
          uint2 packed;
          memcpy(&packed.x, &h01, 4);
          memcpy(&packed.y, &h23, 4);
          reinterpret_cast<uint2*>(dst)[lane] = packed;
        }
      }
    }
    if (hist_vec4) {
      auto* h4 = reinterpret_cast<float4*>(hptr);
      h4[0] = make_float4(h0_0, h0_1, h0_2, h1_0);
      h4[1] = make_float4(h1_1, h1_2, h2_0, h2_1);
      h4[2] = make_float4(h2_2, h3_0, h3_1, h3_2);
    } else {
      hptr[0] = h0_0;
      hptr[1] = h0_1;
      hptr[2] = h0_2;
      hptr[3] = h1_0;
      hptr[4] = h1_1;
      hptr[5] = h1_2;
      hptr[6] = h2_0;
      hptr[7] = h2_1;
      hptr[8] = h2_2;
      hptr[9] = h3_0;
      hptr[10] = h3_1;
      hptr[11] = h3_2;
    }
    return;
  }

  // General path: arbitrary kernel (2..8) and head_dim (1..512), zero stack spills.
  __shared__ float smem_y[512];
  const int hist_len = s.kernel - 1;
  for (int t = 0; t < s.n; ++t) {
    const std::int64_t gt = base_t + t;
    const float* crow = s.dynamic ? (s.coeffs + (((gt * s.heads) + h) * s.kernel)) : nullptr;
    float ss = 0.0f;
    for (int d = lane; d < s.head_dim; d += 32) {
      const int c = (h * s.head_dim) + d;
      const float xv = s.x[(gt * s.width) + c];
      const float* tap_row = s.taps + (static_cast<std::int64_t>(c) * s.kernel);
      float* hist = s.hists[o] + (static_cast<std::int64_t>(c) * hist_len);
      float sum = 0.0f;
      if (s.dynamic) {
        for (int j = 0; j < hist_len; ++j) {
          sum = fmaf(tap_row[j] + crow[s.kernel - 1 - j], hist[j], sum);
        }
        sum = fmaf(tap_row[hist_len] + crow[0], xv, sum);
      } else {
        for (int j = 0; j < hist_len; ++j) {
          sum = fmaf(tap_row[j], hist[j], sum);
        }
        sum = fmaf(tap_row[hist_len], xv, sum);
      }
      if (s.residual) sum += xv;
      const float y = __fmul_rn(sum, s.scale);
      for (int j = 0; j < hist_len - 1; ++j) hist[j] = hist[j + 1];
      hist[hist_len - 1] = xv;
      ss += y * y;
      smem_y[d] = y;
    }
    float inv = 1.0f;
    if (s.post_kind != static_cast<std::uint8_t>(ShortConvPostKind::kNone)) {
      inv = PostOpScale(WarpSum32(ss), s.head_dim, s.post_kind, s.post_eps, s.post_threshold);
    }
    const std::int64_t dst_row =
        s.ids_i32 ? static_cast<std::int64_t>(static_cast<const std::int32_t*>(s.ids[o])[t])
                  : static_cast<const std::int64_t*>(s.ids[o])[t];
    if (dst_row >= 0 && dst_row < s.cache_rows[o]) {
      for (int d = lane; d < s.head_dim; d += 32) {
        const float v = smem_y[d] * inv;
        const int c = (h * s.head_dim) + d;
        if (s.dst_f32) {
          static_cast<float*>(s.caches[o])[(dst_row * s.cache_stride[o]) + c] = v;
        } else {
          static_cast<half*>(s.caches[o])[(dst_row * s.cache_stride[o]) + c] =
              ggml_cuda_cast<half>(v);
        }
      }
    }
  }
}

}  // namespace

std::expected<void, KernelFailure> RunShortConvKvPrep(LaunchContext& launch,
                                                      std::span<ggml_tensor* const> nodes) {
  std::array<const ggml_tensor*, kShortConvKvPrepMaxNodes> cnodes{};
  if (nodes.size() > cnodes.size()) return CheckShortConvKvPrep({});
  for (std::size_t i = 0; i < nodes.size(); ++i) cnodes[i] = nodes[i];
  const auto cspan = std::span<const ggml_tensor* const>(cnodes.data(), nodes.size());
  if (auto checked = CheckShortConvKvPrep(cspan); !checked) return checked;
  auto parsed = ParseShortConvKvPrep(cspan);
  if (!parsed) return std::unexpected(parsed.error());
  const ShortConvKvPrepSpec spec = *parsed;

  ShortConvPrepArgs args{};
  unsigned max_blocks_x = 0;
  for (int s = 0; s < spec.sides; ++s) {
    const ShortConvKvPrepSide& src = spec.side[static_cast<std::size_t>(s)];
    ShortConvPrepSideArgs& dst = args.side[static_cast<std::size_t>(s)];
    dst.x = static_cast<const float*>(src.x->data);
    dst.taps = static_cast<const float*>(src.taps->data);
    dst.coeffs = src.coeffs != nullptr ? static_cast<const float*>(src.coeffs->data) : nullptr;
    dst.width = src.width;
    dst.n = src.n;
    dst.owners = src.owners;
    dst.kernel = src.kernel;
    dst.heads = src.heads;
    dst.head_dim = src.head_dim;
    dst.scale = src.scale;
    dst.post_eps = src.post_eps;
    dst.post_threshold = src.post_threshold;
    dst.post_kind = static_cast<std::uint8_t>(src.post_kind);
    dst.dynamic = src.dynamic;
    dst.residual = src.residual;
    dst.dst_f32 = src.dst_f32;
    dst.ids_i32 = src.ids_i32;
    dst.preload_taps = IsStaticWeightTensor(src.taps);
    const std::size_t dst_elem = src.dst_f32 ? sizeof(float) : sizeof(half);
    for (int o = 0; o < src.owners; ++o) {
      const auto oi = static_cast<std::size_t>(o);
      dst.hists[oi] = static_cast<float*>(src.hists[oi]->data);
      dst.caches[oi] = src.caches[oi]->data;
      dst.ids[oi] = src.ids[oi]->data;
      dst.cache_stride[oi] = static_cast<std::int64_t>(src.caches[oi]->nb[1] / dst_elem);
      dst.cache_rows[oi] = src.caches[oi]->ne[1];
    }
    max_blocks_x = std::max(max_blocks_x, static_cast<unsigned>(src.owners * src.heads));
  }
  const unsigned sides = static_cast<unsigned>(spec.sides);
  return launch.Run(base::Bytes(0), [args, max_blocks_x, sides](ggml_backend_cuda_context& ctx) {
    const auto params =
        ggml_cuda_kernel_launch_params(dim3(max_blocks_x, sides), dim3(32), 0, ctx.stream());
    ggml_cuda_kernel_launch(ShortConvKvPrepKernel, params, args);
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

}  // namespace llmp::kernels::ggml
