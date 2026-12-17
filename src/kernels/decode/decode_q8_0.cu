// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Every template over GGML's Q8_0 blocks.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <string>

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/templates.cuh"
#include "kernels/device/device_features.cuh"

namespace llmp::kernels::decode {
namespace {

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(__MUSACC__)

__device__ __forceinline__ void LoadQ8HalfBlock(const std::uint8_t* wrow, std::uint32_t kb,
                                                std::uint32_t word, uint2& packed, float& d) {
  const std::uint8_t* block = wrow + (static_cast<std::uint64_t>(kb) * kQ8_0BlockBytes);
  const std::uint8_t* q = block + 2U + (4U * word);
  const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(q);
  const auto* aligned = reinterpret_cast<const std::uint32_t*>(addr & ~std::uintptr_t{3});
  const unsigned shift = static_cast<unsigned>((addr & 2U) * 8U);
  const std::uint32_t w0 = __ldg(aligned);
  const std::uint32_t w1 = __ldg(aligned + 1);
  const std::uint32_t w2 = shift != 0U ? __ldg(reinterpret_cast<const unsigned short*>(q + 6)) : 0U;
  const unsigned short dh = (shift != 0U && word == 0U)
                                ? static_cast<unsigned short>(w0 & 0xFFFFU)
                                : __ldg(reinterpret_cast<const unsigned short*>(block));
  d = __half2float(__ushort_as_half(dh));
  packed.x = __funnelshift_r(w0, w1, shift);
  packed.y = __funnelshift_r(w1, w2, shift);
}

// The L2 prefetch measured on the integrated profile (bandwidth-bound LPDDR;
// execution::IntegratedBlockScaledProfile), which the host selects at launch.
template <bool Prefetch>
__device__ __forceinline__ void PrefetchQ8BlockL2(const std::uint8_t* wrow, std::uint32_t kb) {
  if constexpr (Prefetch) {
    const std::uint8_t* at = wrow + (static_cast<std::uint64_t>(kb) * kQ8_0BlockBytes) + 2U;
    asm volatile("prefetch.global.L2 [%0];" : : "l"(at));
  } else {
    (void)wrow;
    (void)kb;
  }
}

// Convert four signed int8 bytes in `word` to exact F32 values using full-rate
// PRMT + FADD (IEEE-754 2^23 magic bias), avoiding quarter-rate I2F on Blackwell.
__device__ __forceinline__ float4 Int8x4ToFloat4(std::uint32_t word) {
  constexpr std::uint32_t kMagic = 0x4B000000U;  // 8388608.0f
  constexpr float kBias = 8388736.0f;            // 8388608.0f + 128.0f
  const std::uint32_t u = word ^ 0x80808080U;
  return make_float4(__uint_as_float(__byte_perm(u, kMagic, 0x7540U)) - kBias,
                     __uint_as_float(__byte_perm(u, kMagic, 0x7541U)) - kBias,
                     __uint_as_float(__byte_perm(u, kMagic, 0x7542U)) - kBias,
                     __uint_as_float(__byte_perm(u, kMagic, 0x7543U)) - kBias);
}

// Block-per-output-row F32-activation Q8_0 kernel (Warps * 32 threads/block,
// 4 threads per 32-element block_q8_0). Double-buffered packed uint2 codes,
// zero-I2F PRMT+FADD decode, factored per-block scale, the measured profile's
// L2 prefetch (Prefetch), and
// deterministic row-invariant summation across C1..C4.
template <int Cols, int Warps, bool ExactRows, bool Pdl, bool Prefetch>
__global__ void __launch_bounds__(Warps * 32) Q8BlockRowKernel(const Args a) {
  constexpr std::uint32_t kBlocksPerIter = static_cast<std::uint32_t>(Warps * 8);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t n = blockIdx.x;
  if (n >= a.outputs) {
    return;
  }
  const std::uint32_t row = a.first + n;
  const std::uint32_t blocks = a.w.k / kQ8_0Block;
  const std::uint32_t word = 2U * (tid & 3U);
  const std::uint8_t* wrow = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  if constexpr (Pdl) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if ((tid >> 2U) < blocks) {
      const auto* first = wrow + (static_cast<std::uint64_t>(tid >> 2U) * kQ8_0BlockBytes) + 2U;
      asm volatile("prefetch.global.L2 [%0];" : : "l"(first));
    }
    cudaGridDependencySynchronize();
#endif
    asm volatile("" : : : "memory");
  }
  float acc[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) acc[t] = 0.0f;

  std::uint32_t kb = tid >> 2U;
  if (kb < blocks) {
    uint2 cur_q;
    float cur_d;
    LoadQ8HalfBlock(wrow, kb, word, cur_q, cur_d);
    if (kb + kBlocksPerIter < blocks) PrefetchQ8BlockL2<Prefetch>(wrow, kb + kBlocksPerIter);
    for (; kb < blocks; kb += kBlocksPerIter) {
      const std::uint32_t next_kb = kb + kBlocksPerIter;
      if (kb + (2U * kBlocksPerIter) < blocks)
        PrefetchQ8BlockL2<Prefetch>(wrow, kb + (2U * kBlocksPerIter));
      uint2 nxt_q;
      float nxt_d;
      if (next_kb < blocks) {
        LoadQ8HalfBlock(wrow, next_kb, word, nxt_q, nxt_d);
      }
      const float4 w0 = Int8x4ToFloat4(cur_q.x);
      const float4 w1 = Int8x4ToFloat4(cur_q.y);
      const std::uint32_t x_off = (kb * kQ8_0Block) + (word * 4U);
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (ExactRows || static_cast<std::uint32_t>(t) < a.rows) {
          const auto* xp = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + x_off);
          const float4 xv0 = xp[0];
          const float4 xv1 = xp[1];
          float s = fmaf(w0.x, xv0.x, 0.0f);
          s = fmaf(w0.y, xv0.y, s);
          s = fmaf(w0.z, xv0.z, s);
          s = fmaf(w0.w, xv0.w, s);
          s = fmaf(w1.x, xv1.x, s);
          s = fmaf(w1.y, xv1.y, s);
          s = fmaf(w1.z, xv1.z, s);
          s = fmaf(w1.w, xv1.w, s);
          acc[t] = fmaf(cur_d, s, acc[t]);
        }
      }
      if (next_kb < blocks) {
        cur_q = nxt_q;
        cur_d = nxt_d;
      }
    }
  }
  if constexpr (Pdl) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
  }
  __shared__ float smem[Warps][Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (ExactRows || static_cast<std::uint32_t>(t) < a.rows) {
      const float ws = WarpSum(acc[t]);
      if (lane == 0) smem[warp][t] = ws;
    }
  }
  __syncthreads();
  if (tid == 0) {
    const float scale = RowScale(a.w, row);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (ExactRows || static_cast<std::uint32_t>(t) < a.rows) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) total += smem[w][t];
        a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = total * scale;
      }
    }
  }
}

// Two output rows per block for multi-column F32-activation Q8_0: loads each
// activation float4 pair once and reuses it across both rows, halving F32
// activation L1/L2 traffic while preserving bit-exact per-row arithmetic and
// 4-warp reduction order with Q8BlockRowKernel<Cols, 4>.
template <int Cols, bool Pdl, bool Prefetch>
__global__ void __launch_bounds__(128) Q8BlockRow2Kernel(const Args a) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t n0 = 2U * blockIdx.x;
  if (n0 + 1U >= a.outputs) {
    return;
  }
  const std::uint32_t row0 = a.first + n0;
  const std::uint32_t blocks = a.w.k / kQ8_0Block;
  const std::uint32_t word = 2U * (tid & 3U);
  const std::uint8_t* wrow0 = a.w.data + (static_cast<std::uint64_t>(row0) * a.w.row_bytes);
  const std::uint8_t* wrow1 = wrow0 + a.w.row_bytes;
  if constexpr (Pdl) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if ((tid >> 2U) < blocks) {
      const std::uint64_t off = (static_cast<std::uint64_t>(tid >> 2U) * kQ8_0BlockBytes) + 2U;
      asm volatile("prefetch.global.L2 [%0];" : : "l"(wrow0 + off));
      asm volatile("prefetch.global.L2 [%0];" : : "l"(wrow1 + off));
    }
    cudaGridDependencySynchronize();
#endif
    asm volatile("" : : : "memory");
  }
  float acc0[Cols];
  float acc1[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    acc0[t] = 0.0f;
    acc1[t] = 0.0f;
  }

  std::uint32_t kb = tid >> 2U;
  if (kb < blocks) {
    uint2 cur_q0, cur_q1;
    float cur_d0, cur_d1;
    LoadQ8HalfBlock(wrow0, kb, word, cur_q0, cur_d0);
    LoadQ8HalfBlock(wrow1, kb, word, cur_q1, cur_d1);
    if (kb + 32U < blocks) {
      PrefetchQ8BlockL2<Prefetch>(wrow0, kb + 32U);
      PrefetchQ8BlockL2<Prefetch>(wrow1, kb + 32U);
    }
    for (; kb < blocks; kb += 32U) {
      const std::uint32_t next_kb = kb + 32U;
      if (kb + 64U < blocks) {
        PrefetchQ8BlockL2<Prefetch>(wrow0, kb + 64U);
        PrefetchQ8BlockL2<Prefetch>(wrow1, kb + 64U);
      }
      uint2 nxt_q0, nxt_q1;
      float nxt_d0, nxt_d1;
      if (next_kb < blocks) {
        LoadQ8HalfBlock(wrow0, next_kb, word, nxt_q0, nxt_d0);
        LoadQ8HalfBlock(wrow1, next_kb, word, nxt_q1, nxt_d1);
      }
      const float4 w00 = Int8x4ToFloat4(cur_q0.x);
      const float4 w01 = Int8x4ToFloat4(cur_q0.y);
      const float4 w10 = Int8x4ToFloat4(cur_q1.x);
      const float4 w11 = Int8x4ToFloat4(cur_q1.y);
      const std::uint32_t x_off = (kb * kQ8_0Block) + (word * 4U);
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        const auto* xp = reinterpret_cast<const float4*>(
            a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + x_off);
        const float4 xv0 = xp[0];
        const float4 xv1 = xp[1];
        float s0 = fmaf(w00.x, xv0.x, 0.0f);
        s0 = fmaf(w00.y, xv0.y, s0);
        s0 = fmaf(w00.z, xv0.z, s0);
        s0 = fmaf(w00.w, xv0.w, s0);
        s0 = fmaf(w01.x, xv1.x, s0);
        s0 = fmaf(w01.y, xv1.y, s0);
        s0 = fmaf(w01.z, xv1.z, s0);
        s0 = fmaf(w01.w, xv1.w, s0);
        acc0[t] = fmaf(cur_d0, s0, acc0[t]);

        float s1 = fmaf(w10.x, xv0.x, 0.0f);
        s1 = fmaf(w10.y, xv0.y, s1);
        s1 = fmaf(w10.z, xv0.z, s1);
        s1 = fmaf(w10.w, xv0.w, s1);
        s1 = fmaf(w11.x, xv1.x, s1);
        s1 = fmaf(w11.y, xv1.y, s1);
        s1 = fmaf(w11.z, xv1.z, s1);
        s1 = fmaf(w11.w, xv1.w, s1);
        acc1[t] = fmaf(cur_d1, s1, acc1[t]);
      }
      if (next_kb < blocks) {
        cur_q0 = nxt_q0;
        cur_d0 = nxt_d0;
        cur_q1 = nxt_q1;
        cur_d1 = nxt_d1;
      }
    }
  }
  if constexpr (Pdl) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
  }
  __shared__ float smem[2][4][Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    const float ws0 = WarpSum(acc0[t]);
    const float ws1 = WarpSum(acc1[t]);
    if (lane == 0) {
      smem[0][warp][t] = ws0;
      smem[1][warp][t] = ws1;
    }
  }
  __syncthreads();
  if (tid < 2U) {
    const std::uint32_t r = tid;
    const float scale = RowScale(a.w, row0 + r);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      const float total = smem[r][0][t] + smem[r][1][t] + smem[r][2][t] + smem[r][3][t];
      a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n0 + r] = total * scale;
    }
  }
}

template <typename KernelPdl, typename KernelPlain>
Status LaunchWithPdl(KernelPdl kpdl, KernelPlain kplain, dim3 grid, dim3 block, const Args& a,
                     Stream stream) {
  auto* s = static_cast<cudaStream_t>(stream);
  cudaFuncAttributes attributes{};
  const cudaError_t queried = cudaFuncGetAttributes(&attributes, kpdl);
  if (queried != cudaSuccess) {
    return std::unexpected(std::string("llmp.decode.vector.pdl attributes: ") +
                           cudaGetErrorString(queried));
  }
  if (attributes.binaryVersion >= 90 && attributes.ptxVersion >= 90) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.stream = s;
    config.attrs = &attribute;
    config.numAttrs = 1;
    const cudaError_t launched = cudaLaunchKernelEx(&config, kpdl, a);
    if (launched != cudaSuccess) {
      return std::unexpected(std::string("llmp.decode.vector.pdl launch: ") +
                             cudaGetErrorString(launched));
    }
    return Launched("llmp.decode.vector.pdl");
  }
  kplain<<<grid, block, 0, s>>>(a);
  return Launched("llmp.decode.vector");
}

template <int Cols, bool ExactRows, bool Prefetch>
Status LaunchQ8BlockRowWith(const Args& a, Stream stream) {
  if constexpr (ExactRows && Cols >= 2 && Cols <= 4) {
    if (a.outputs >= 512U && (a.outputs & 1U) == 0U) {
      return LaunchWithPdl(Q8BlockRow2Kernel<Cols, true, Prefetch>,
                           Q8BlockRow2Kernel<Cols, false, Prefetch>, dim3(a.outputs / 2U),
                           dim3(128U), a, stream);
    }
  }
  if (a.outputs <= 256U && a.w.k >= 2048U) {
    return LaunchWithPdl(Q8BlockRowKernel<Cols, 8, ExactRows, true, Prefetch>,
                         Q8BlockRowKernel<Cols, 8, ExactRows, false, Prefetch>, dim3(a.outputs),
                         dim3(256U), a, stream);
  }
  return LaunchWithPdl(Q8BlockRowKernel<Cols, 4, ExactRows, true, Prefetch>,
                       Q8BlockRowKernel<Cols, 4, ExactRows, false, Prefetch>, dim3(a.outputs),
                       dim3(128U), a, stream);
}

// Whether the current device is of the measured integrated profile, read
// once per device.
bool MeasuredProfile() {
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int> cache[64] = {};
  const int cached = cache[device].load(std::memory_order_relaxed);
  if (cached != 0) return cached == 2;
  const bool profile = ::llmp::kernels::device::IntegratedBlockScaledDevice(device);
  cache[device].store(profile ? 2 : 1, std::memory_order_relaxed);
  return profile;
}

template <int Cols, bool ExactRows>
Status LaunchQ8BlockRow(const Args& a, Stream stream) {
  return MeasuredProfile() ? LaunchQ8BlockRowWith<Cols, ExactRows, true>(a, stream)
                           : LaunchQ8BlockRowWith<Cols, ExactRows, false>(a, stream);
}

Status LaunchQ8Vector(const Args& a, Stream stream) {
  if (a.outputs == 0U || a.rows == 0U) return Launched("llmp.decode.vector");
  if (a.rows == 1U) return LaunchQ8BlockRow<1, true>(a, stream);
  if (a.rows == 2U) return LaunchQ8BlockRow<2, true>(a, stream);
  if (a.rows == 3U) return LaunchQ8BlockRow<3, true>(a, stream);
  if (a.rows == 4U) return LaunchQ8BlockRow<4, true>(a, stream);
  if (a.rows <= 8U) return LaunchQ8BlockRow<8, false>(a, stream);
  return LaunchQ8BlockRow<16, false>(a, stream);
}

constexpr DecoderKernels kQ8_0 = [] {
  auto kernels = KernelsOf<Q8_0Blocks>();
  kernels.by_template[static_cast<int>(Template::kVector)] = &LaunchQ8Vector;
  return kernels;
}();
#else
constexpr DecoderKernels kQ8_0 = KernelsOf<Q8_0Blocks>();
#endif
constexpr DecoderKernels kQ8_1 = KernelsOf<Q8_1Blocks>();
constexpr DecoderKernels kQ8_K = KernelsOf<Q8_KBlocks>();

}  // namespace

const DecoderKernels* Q8_0Kernels(DecoderId id) {
  if (id == DecoderId::kQ8_0Blocks) return &kQ8_0;
  if (id == DecoderId::kQ8_1Blocks) return &kQ8_1;
  if (id == DecoderId::kQ8_KBlocks) return &kQ8_K;
  return nullptr;
}

}  // namespace llmp::kernels::decode
