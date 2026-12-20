// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Explicit block32 signed16 activation recipe. Scalar four-warp MMVQ ownership and shared/warp
// reduction adapted from llmp vecq.cu (GGML MMVQ lineage, MIT). New FP32 signed-16 two-plane
// activation arithmetic is explicitly approximate, not an F32 API override.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include "kernels/decode/i16_products.h"

namespace llmp::kernels::decode::i16 {
namespace {
constexpr unsigned kMask = 0xffffffffU;
__device__ __forceinline__ void Wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  asm volatile("" : : : "memory");
}
__device__ __forceinline__ void Signal() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}
__device__ float WarpMax(float v) {
#pragma unroll
  for (int d = 16; d > 0; d /= 2) v = fmaxf(v, __shfl_xor_sync(kMask, v, d));
  return v;
}
__device__ float WarpSum(float v) {
#pragma unroll
  for (int d = 16; d > 0; d /= 2) v += __shfl_xor_sync(kMask, v, d);
  return v;
}
__device__ int Quant(float x, float d) {
  return max(-32512, min(32512, __float2int_rn(__fdiv_rn(x, d))));
}
__global__ __launch_bounds__(256) void Prepare(const float* x, std::uint64_t pitch, unsigned blocks,
                                               unsigned rows, I16Block* output) {
  Signal();  // Launch eligibility only; successors still wait for completion and stores.
  const unsigned lane = threadIdx.x & 31U;
  const std::uint64_t b = static_cast<std::uint64_t>(blockIdx.x) * 8U + (threadIdx.x >> 5U);
  if (b >= static_cast<std::uint64_t>(blocks) * rows) return;
  const auto row = b / blocks;
  const auto kb = b % blocks;
  Wait();
  const float value = x[row * pitch + kb * 32U + lane];
  const bool nonfinite = __any_sync(kMask, !isfinite(value));
  const float amax = WarpMax(isfinite(value) ? fabsf(value) : 0.0f);
  bool fallback = nonfinite || (amax != 0.0f && (amax < 0x1p-96f || amax > 0x1p96f));
  float d = 0.0f;
  int hi = 0, lo = 0;
  // Uniform invalid decision precedes every float-to-int conversion.
  if (!fallback && amax != 0.0f) {
    d = __fdiv_rn(amax, 32512.0f);
    const int q = Quant(value, d);
    lo = q & 255;
    if (lo >= 128) lo -= 256;  // sign-extended low byte, including legal -128
    hi = (q - lo) / 256;
  }
  if (fallback) {
    d = -1.0f;
    hi = 0;
    lo = 0;
  }
  // Every lane participates in shuffles, even lanes that do not store words.
  unsigned packed_hi = 0, packed_lo = 0;
#pragma unroll
  for (unsigned byte = 0; byte < 4; ++byte) {
    const int source = static_cast<int>(4U * (lane & 7U) + byte);
    packed_hi |= (static_cast<unsigned>(__shfl_sync(kMask, hi, source)) & 255U) << (8U * byte);
    packed_lo |= (static_cast<unsigned>(__shfl_sync(kMask, lo, source)) & 255U) << (8U * byte);
  }
  if (lane == 0) {
    output[b].d = d;
    output[b].padding = 0;
  }
  if (lane < 8) {
    output[b].hi[lane] = static_cast<std::int32_t>(packed_hi);
    output[b].lo[lane] = static_cast<std::int32_t>(packed_lo);
  }
}
__device__ __forceinline__ std::uint32_t LoadWeightU32(const std::uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  std::uint32_t v;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}
__device__ __forceinline__ unsigned short LoadWeightU16(const unsigned short* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  unsigned short v;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}
// Exact bounded eight-byte payload load. q is two-byte aligned; floor(q/4)
// is q or q-2 (inside its own Q8 block). Last ushort ends at q+7.
__device__ __forceinline__ int2 WeightWords(const std::uint8_t* q) {
  const auto address = reinterpret_cast<std::uintptr_t>(q);
  const auto* base = reinterpret_cast<const std::uint32_t*>(address & ~std::uintptr_t{3});
  const unsigned shift = static_cast<unsigned>((address & 2U) * 8U);
  const auto a = LoadWeightU32(base), b = LoadWeightU32(base + 1);
  if (shift == 0U) {
    return make_int2(static_cast<int>(a), static_cast<int>(b));
  }
  const std::uint32_t tail = LoadWeightU16(reinterpret_cast<const unsigned short*>(q + 6));
  return make_int2(static_cast<int>(__funnelshift_r(a, b, shift)),
                   static_cast<int>(__funnelshift_r(b, tail, shift)));
}
struct DotArgs {
  Operand weight;
  const float* x;
  const I16Block* prepared;
  float* y;
  std::uint64_t x_pitch, y_pitch;
  unsigned first, outputs, rows;
};
__device__ __forceinline__ void PrefetchWeight(const DotArgs& a, unsigned row, unsigned kb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const auto* at = a.weight.data + static_cast<std::uint64_t>(row) * a.weight.row_bytes +
                   static_cast<std::uint64_t>(kb) * 34U + 2U;
  asm volatile("prefetch.global.L2 [%0];" : : "l"(at));
#else
  (void)a;
  (void)row;
  (void)kb;
#endif
}
template <int Cols>
__global__ __launch_bounds__(128, 1) void Dot(const DotArgs a) {
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U, warp = tid >> 5U;
  const unsigned n = blockIdx.x;
  if (n >= a.outputs) return;
  const unsigned row = a.first + n;
  const unsigned blocks = a.weight.k / 32U;
  const unsigned word = 2U * (tid & 3U);
  if (tid / 4U < blocks) PrefetchWeight(a, row, tid / 4U);
  Wait();
  float acc[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) acc[t] = 0.0f;
  for (unsigned kb = tid / 4U; kb < blocks; kb += 32U) {
    if (kb + 64U < blocks) PrefetchWeight(a, row, kb + 64U);
    const auto* block = a.weight.data + static_cast<std::uint64_t>(row) * a.weight.row_bytes +
                        static_cast<std::uint64_t>(kb) * 34U;
    const float dw = __half2float(
        __ushort_as_half(LoadWeightU16(reinterpret_cast<const unsigned short*>(block))));
    const int2 weight_words = WeightWords(block + 2U + 4U * word);
    const int w0 = weight_words.x, w1 = weight_words.y;
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<unsigned>(t) < a.rows) {
        const auto& b = a.prepared[static_cast<std::uint64_t>(t) * blocks + kb];
        const float d = b.d;
        if (d < 0.0f) {
          // Explicit raw-F32 block fallback; this thread owns eight values.
#pragma unroll
          for (unsigned i = 0; i < 8; ++i) {
            const unsigned packed = static_cast<unsigned>(i < 4 ? w0 : w1);
            const auto q = static_cast<std::int8_t>((packed >> (8U * (i & 3U))) & 255U);
            const float decoded = dw * static_cast<float>(q);
            const float value =
                a.x[static_cast<std::uint64_t>(t) * a.x_pitch + kb * 32U + word * 4U + i];
            acc[t] = fmaf(decoded, value, acc[t]);
          }
        } else {
          const int2 high = __ldg(reinterpret_cast<const int2*>(b.hi + word));
          const int2 low = __ldg(reinterpret_cast<const int2*>(b.lo + word));
          int hi_sum = __dp4a(w0, high.x, 0);
          hi_sum = __dp4a(w1, high.y, hi_sum);
          int lo_sum = __dp4a(w0, low.x, 0);
          lo_sum = __dp4a(w1, low.y, lo_sum);
          // |combined| <= 8*128*32512 = 33292288, safely inside int32.
          const int combined = 256 * hi_sum + lo_sum;
          const float dot = d * static_cast<float>(combined);
          acc[t] = fmaf(dw, dot, acc[t]);
        }
      }
    }
  }
  Signal();  // Last W/prepared/raw-X read precedes this signal.
  __shared__ float partial[3][Cols][32];
  if (warp > 0) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) partial[warp - 1U][t][lane] = acc[t];
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<unsigned>(t) < a.rows) {
#pragma unroll
        for (int w = 0; w < 3; ++w) acc[t] += partial[w][t][lane];
        const float sum = WarpSum(acc[t]);
        if (lane == 0) a.y[static_cast<std::uint64_t>(t) * a.y_pitch + n] = sum;
      }
    }
  }
}
// The fallback-or-dual-DP4A product of one thread's eight values (Dot<1>'s).
__device__ __forceinline__ float BlockProduct(float acc, float dw, int2 w, float d, int2 high,
                                              int2 low, const float* x) {
  if (d < 0.0f) {
    // Explicit raw-F32 block fallback; this thread owns eight values.
#pragma unroll 1
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned packed = static_cast<unsigned>(i < 4 ? w.x : w.y);
      const auto q = static_cast<std::int8_t>((packed >> (8U * (i & 3U))) & 255U);
      const float decoded = dw * static_cast<float>(q);
      acc = fmaf(decoded, x[i], acc);
    }
    return acc;
  }
  int hi_sum = __dp4a(w.x, high.x, 0);
  hi_sum = __dp4a(w.y, high.y, hi_sum);
  int lo_sum = __dp4a(w.x, low.x, 0);
  lo_sum = __dp4a(w.y, low.y, lo_sum);
  // |combined| <= 8*128*32512 = 33292288, safely inside int32.
  const int combined = 256 * hi_sum + lo_sum;
  const float dot = d * static_cast<float>(combined);
  return fmaf(dw, dot, acc);
}
// Outs outputs a block, the rows in passes of P: each output's arithmetic
// (thread ownership, block order, fallback and reduction) is Dot<1>'s, so
// the outputs a block shares and the passes over its rows only change how
// often weights and prepared activations are read, never a sum. A step
// issues all its loads (weights, then each row's scale and both planes,
// read even for a raw-F32 block) before any product, so they overlap.
template <int P, int Outs>
__global__ __launch_bounds__(128, 1) void MultiDot(const DotArgs a) {
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U, warp = tid >> 5U;
  const unsigned n = Outs * blockIdx.x;
  if (n >= a.outputs) return;
  const unsigned blocks = a.weight.k / 32U;
  const unsigned word = 2U * (tid & 3U);
#pragma unroll
  for (unsigned output = 0; output < Outs; ++output)
    if (n + output < a.outputs && tid / 4U < blocks)
      PrefetchWeight(a, a.first + n + output, tid / 4U);
  Wait();
  __shared__ float partial[3][P][Outs][32];
  for (unsigned r0 = 0; r0 < a.rows; r0 += P) {
    const unsigned rows = min(a.rows - r0, static_cast<unsigned>(P));
    const bool last = r0 + P >= a.rows;
    float acc[P][Outs] = {};
    for (unsigned kb = tid / 4U; kb < blocks; kb += 32U) {
      float dw[Outs] = {};
      int2 weights[Outs] = {};
#pragma unroll
      for (unsigned output = 0; output < Outs; ++output) {
        if (n + output < a.outputs) {
          if (r0 == 0 && kb + 64U < blocks) PrefetchWeight(a, a.first + n + output, kb + 64U);
          const auto* block =
              a.weight.data +
              static_cast<std::uint64_t>(a.first + n + output) * a.weight.row_bytes +
              static_cast<std::uint64_t>(kb) * 34U;
          dw[output] = __half2float(
              __ushort_as_half(LoadWeightU16(reinterpret_cast<const unsigned short*>(block))));
          weights[output] = WeightWords(block + 2U + 4U * word);
        }
      }
      float ds[P] = {};
      int2 highs[P] = {}, lows[P] = {};
#pragma unroll
      for (int t = 0; t < P; ++t) {
        if (static_cast<unsigned>(t) < rows) {
          const auto& b = a.prepared[static_cast<std::uint64_t>(r0 + t) * blocks + kb];
          ds[t] = __ldg(&b.d);
          highs[t] = __ldg(reinterpret_cast<const int2*>(b.hi + word));
          lows[t] = __ldg(reinterpret_cast<const int2*>(b.lo + word));
        }
      }
#pragma unroll
      for (int t = 0; t < P; ++t) {
        if (static_cast<unsigned>(t) < rows) {
          const float* x =
              a.x + static_cast<std::uint64_t>(r0 + t) * a.x_pitch + kb * 32U + word * 4U;
#pragma unroll
          for (unsigned output = 0; output < Outs; ++output)
            if (n + output < a.outputs)
              acc[t][output] = BlockProduct(acc[t][output], dw[output], weights[output], ds[t],
                                            highs[t], lows[t], x);
        }
      }
    }
    if (last) Signal();           // Last W/prepared/raw-X read precedes this signal.
    if (r0 > 0) __syncthreads();  // the previous pass's partials are read
    if (warp > 0) {
#pragma unroll
      for (int t = 0; t < P; ++t)
#pragma unroll
        for (unsigned output = 0; output < Outs; ++output)
          partial[warp - 1U][t][output][lane] = acc[t][output];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int t = 0; t < P; ++t) {
        if (static_cast<unsigned>(t) < rows) {
#pragma unroll
          for (unsigned output = 0; output < Outs; ++output) {
            if (n + output < a.outputs) {
#pragma unroll
              for (int w = 0; w < 3; ++w) acc[t][output] += partial[w][t][output][lane];
              const float sum = WarpSum(acc[t][output]);
              if (lane == 0) a.y[static_cast<std::uint64_t>(r0 + t) * a.y_pitch + n + output] = sum;
            }
          }
        }
      }
    }
  }
}
struct DotGluArgs {
  Operand gate;
  Operand up;
  const float* x = nullptr;
  const I16Block* prepared = nullptr;
  float* y = nullptr;
  std::uint64_t x_pitch = 0, y_pitch = 0;
  unsigned gate_first = 0, up_first = 0, outputs = 0, rows = 0;
  std::uint8_t glu_kind = 0;
  float glu_limit = 0.0f;
  float glu_up_limit = 0.0f;
};
__device__ __forceinline__ float ApplyGlu(std::uint8_t kind, float g, float u, float limit,
                                          float up_limit) {
  switch (static_cast<ir::GluKind>(kind)) {
    case ir::GluKind::kGeGluErf:
      return 0.5f * g * (1.0f + erff(g * 0.70710678118654752f)) * u;
    case ir::GluKind::kGeGluTanh:
      return 0.5f * g * (1.0f + tanhf(0.79788456080286536f * (g + (0.044715f * g * g * g)))) * u;
    case ir::GluKind::kSwiGluClamp: {
      const float gc = fminf(g, limit);
      const float uc = fminf(fmaxf(u, -limit), limit);
      return (gc / (1.0f + expf(-gc))) * uc;
    }
    case ir::GluKind::kSwiGluSoftcap: {
      const float sig = 1.0f / (1.0f + expf(-g));
      const float gc = limit * tanhf(g * (1.0f / limit));
      const float uc = up_limit * tanhf(u * (1.0f / up_limit));
      return (gc * sig) * uc;
    }
    default:
      return (g / (1.0f + expf(-g))) * u;
  }
}
__device__ __forceinline__ void PrefetchOperand(const Operand& w, unsigned row, unsigned kb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const auto* at = w.data + static_cast<std::uint64_t>(row) * w.row_bytes +
                   static_cast<std::uint64_t>(kb) * 34U + 2U;
  asm volatile("prefetch.global.L2 [%0];" : : "l"(at));
#else
  (void)w;
  (void)row;
  (void)kb;
#endif
}
// Fused gate + up + GLU over shared prepared I16 rows: exact MultiDot
// reduction order for both gate and up, reusing prepared/raw-X loads.
template <int P, int Outs>
__global__ __launch_bounds__(128, 1) void MultiDotGlu(const DotGluArgs a) {
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U, warp = tid >> 5U;
  const unsigned n = Outs * blockIdx.x;
  if (n >= a.outputs) return;
  const unsigned blocks = a.gate.k / 32U;
  const unsigned word = 2U * (tid & 3U);
#pragma unroll
  for (unsigned output = 0; output < Outs; ++output) {
    if (n + output < a.outputs && tid / 4U < blocks) {
      PrefetchOperand(a.gate, a.gate_first + n + output, tid / 4U);
      PrefetchOperand(a.up, a.up_first + n + output, tid / 4U);
    }
  }
  Wait();
  __shared__ float partial[3][2][P][Outs][32];
  for (unsigned r0 = 0; r0 < a.rows; r0 += P) {
    const unsigned rows = min(a.rows - r0, static_cast<unsigned>(P));
    const bool last = r0 + P >= a.rows;
    float acc_g[P][Outs] = {};
    float acc_u[P][Outs] = {};
    for (unsigned kb = tid / 4U; kb < blocks; kb += 32U) {
      float dw_g[Outs] = {}, dw_u[Outs] = {};
      int2 w_g[Outs] = {}, w_u[Outs] = {};
#pragma unroll
      for (unsigned output = 0; output < Outs; ++output) {
        if (n + output < a.outputs) {
          if (r0 == 0 && kb + 64U < blocks) {
            PrefetchOperand(a.gate, a.gate_first + n + output, kb + 64U);
            PrefetchOperand(a.up, a.up_first + n + output, kb + 64U);
          }
          const auto* gb =
              a.gate.data +
              static_cast<std::uint64_t>(a.gate_first + n + output) * a.gate.row_bytes +
              static_cast<std::uint64_t>(kb) * 34U;
          dw_g[output] = __half2float(
              __ushort_as_half(LoadWeightU16(reinterpret_cast<const unsigned short*>(gb))));
          w_g[output] = WeightWords(gb + 2U + 4U * word);
          const auto* ub = a.up.data +
                           static_cast<std::uint64_t>(a.up_first + n + output) * a.up.row_bytes +
                           static_cast<std::uint64_t>(kb) * 34U;
          dw_u[output] = __half2float(
              __ushort_as_half(LoadWeightU16(reinterpret_cast<const unsigned short*>(ub))));
          w_u[output] = WeightWords(ub + 2U + 4U * word);
        }
      }
      float ds[P] = {};
      int2 highs[P] = {}, lows[P] = {};
#pragma unroll
      for (int t = 0; t < P; ++t) {
        if (static_cast<unsigned>(t) < rows) {
          const auto& b = a.prepared[static_cast<std::uint64_t>(r0 + t) * blocks + kb];
          ds[t] = __ldg(&b.d);
          highs[t] = __ldg(reinterpret_cast<const int2*>(b.hi + word));
          lows[t] = __ldg(reinterpret_cast<const int2*>(b.lo + word));
        }
      }
#pragma unroll
      for (int t = 0; t < P; ++t) {
        if (static_cast<unsigned>(t) < rows) {
          const float* x =
              a.x + static_cast<std::uint64_t>(r0 + t) * a.x_pitch + kb * 32U + word * 4U;
#pragma unroll
          for (unsigned output = 0; output < Outs; ++output) {
            if (n + output < a.outputs) {
              acc_g[t][output] = BlockProduct(acc_g[t][output], dw_g[output], w_g[output], ds[t],
                                              highs[t], lows[t], x);
              acc_u[t][output] = BlockProduct(acc_u[t][output], dw_u[output], w_u[output], ds[t],
                                              highs[t], lows[t], x);
            }
          }
        }
      }
    }
    if (last) Signal();           // Last W/prepared/raw-X read precedes this signal.
    if (r0 > 0) __syncthreads();  // the previous pass's partials are read
    if (warp > 0) {
#pragma unroll
      for (int t = 0; t < P; ++t) {
#pragma unroll
        for (unsigned output = 0; output < Outs; ++output) {
          partial[warp - 1U][0][t][output][lane] = acc_g[t][output];
          partial[warp - 1U][1][t][output][lane] = acc_u[t][output];
        }
      }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int t = 0; t < P; ++t) {
        if (static_cast<unsigned>(t) < rows) {
#pragma unroll
          for (unsigned output = 0; output < Outs; ++output) {
            if (n + output < a.outputs) {
#pragma unroll
              for (int w = 0; w < 3; ++w) {
                acc_g[t][output] += partial[w][0][t][output][lane];
                acc_u[t][output] += partial[w][1][t][output][lane];
              }
              const float g_sum = WarpSum(acc_g[t][output]);
              const float u_sum = WarpSum(acc_u[t][output]);
              if (lane == 0) {
                a.y[static_cast<std::uint64_t>(r0 + t) * a.y_pitch + n + output] =
                    ApplyGlu(a.glu_kind, g_sum, u_sum, a.glu_limit, a.glu_up_limit);
              }
            }
          }
        }
      }
    }
  }
}
// Short rows (K at most 1,024: one block per Dot<1> thread, so only 4 * K / 32
// of its 128 threads work) packed: G outputs a block of 32 * ceil(G * 4 *
// blocks / 32) threads, thread t computing Dot<1>'s thread v = t % (4 *
// blocks) of output t / (4 * blocks), with each pass's prepared rows staged
// once in shared memory for all G outputs. Each output's 128 sums (zero for
// the threads Dot<1> leaves idle) then reduce in Dot<1>'s order (lane, then
// the other three warps' lanes in turn, then WarpSum), so the bits are Dot<1>'s.
constexpr unsigned kPackedThreads = 256;
constexpr unsigned kPackedOutputs = 8;
template <int P>
__global__ __launch_bounds__(kPackedThreads) void PackedDot(const DotArgs a, unsigned group) {
  const unsigned blocks = a.weight.k / 32U;
  const unsigned width = 4U * blocks;  // Dot<1>'s working threads an output
  const unsigned local = threadIdx.x / width;
  const unsigned v = threadIdx.x % width;
  const unsigned n = group * blockIdx.x;
  const bool works = local < group && n + local < a.outputs;
  const unsigned kb = v / 4U, word = 2U * (v & 3U);
  __shared__ float sums[kPackedOutputs][P][128];  // [output][row][Dot<1> thread]
  __shared__ I16Block staged[P][32];              // [row][block]
  const std::uint8_t* block =
      works ? a.weight.data + static_cast<std::uint64_t>(a.first + n + local) * a.weight.row_bytes +
                  static_cast<std::uint64_t>(kb) * 34U
            : nullptr;
  if (works) asm volatile("prefetch.global.L2 [%0];" : : "l"(block + 2U));
  Wait();
  // Coherent loads: NVCC schedules this straight-line kernel's invariant (.nc)
  // weight loads above the wait (RE-069), and a kernel before may write W.
  float dw = 0.0f;
  int2 weights = make_int2(0, 0);
  if (works) {
    dw = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(block)));
    const std::uint8_t* q = block + 2U + 4U * word;
    const auto address = reinterpret_cast<std::uintptr_t>(q);
    const auto* base = reinterpret_cast<const std::uint32_t*>(address & ~std::uintptr_t{3});
    const std::uint32_t lo = base[0], hi = base[1];
    const std::uint32_t tail = *reinterpret_cast<const unsigned short*>(q + 6);
    const unsigned shift = static_cast<unsigned>((address & 2U) * 8U);
    weights = make_int2(static_cast<int>(__funnelshift_r(lo, hi, shift)),
                        static_cast<int>(__funnelshift_r(hi, tail, shift)));
  }
  const unsigned lane = threadIdx.x & 31U, warp = threadIdx.x >> 5U;
  for (unsigned r0 = 0; r0 < a.rows; r0 += P) {
    const unsigned rows = min(a.rows - r0, static_cast<unsigned>(P));
    const bool last = r0 + P >= a.rows;
    if (r0 > 0) __syncthreads();  // the previous pass's staged rows and sums are read
    {
      // The pass's rows are contiguous: [row][block], 72 bytes a block.
      const auto* from =
          reinterpret_cast<const uint2*>(a.prepared + static_cast<std::uint64_t>(r0) * blocks);
      constexpr unsigned kWords = sizeof(I16Block) / sizeof(uint2);
      for (unsigned i = threadIdx.x; i < rows * blocks * kWords; i += blockDim.x) {
        const unsigned row = i / (blocks * kWords), rest = i % (blocks * kWords);
        reinterpret_cast<uint2*>(&staged[row][rest / kWords])[rest % kWords] = from[i];
      }
    }
    __syncthreads();
    float acc[P] = {};
#pragma unroll
    for (int t = 0; t < P; ++t) {
      if (works && static_cast<unsigned>(t) < rows) {
        const I16Block& b = staged[t][kb];
        const int2 high = *reinterpret_cast<const int2*>(b.hi + word);
        const int2 low = *reinterpret_cast<const int2*>(b.lo + word);
        acc[t] = BlockProduct(
            0.0f, dw, weights, b.d, high, low,
            a.x + static_cast<std::uint64_t>(r0 + t) * a.x_pitch + kb * 32U + word * 4U);
      }
    }
    if (last) Signal();  // Last W/prepared/raw-X read precedes this signal.
    if (local < group) {
#pragma unroll
      for (int t = 0; t < P; ++t) sums[local][t][v] = acc[t];
    }
    __syncthreads();
    for (unsigned job = warp; job < group * rows; job += blockDim.x / 32U) {
      const unsigned output = job / rows, t = job % rows;
      if (n + output >= a.outputs) continue;
      // Dot<1>'s idle threads hold zero sums.
      float sum = lane < width ? sums[output][t][lane] : 0.0f;
#pragma unroll
      for (unsigned w = 1; w < 4; ++w)
        sum += 32U * w + lane < width ? sums[output][t][32U * w + lane] : 0.0f;
      sum = WarpSum(sum);
      if (lane == 0) a.y[static_cast<std::uint64_t>(r0 + t) * a.y_pitch + n + output] = sum;
    }
  }
}
// Attribute queries are current-device, no stale process-wide cache.
template <class Kernel, class... A>
Status Launch(Kernel kernel, dim3 grid, dim3 block, Stream stream, A... args) {
  cudaFuncAttributes attributes{};
  auto e = cudaFuncGetAttributes(&attributes, kernel);
  if (e != cudaSuccess) return std::unexpected(cudaGetErrorString(e));
  if (attributes.binaryVersion >= 90 && attributes.ptxVersion >= 90) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.stream = static_cast<cudaStream_t>(stream);
    config.attrs = &attribute;
    config.numAttrs = 1;
    e = cudaLaunchKernelEx(&config, kernel, args...);
  } else {
    void* parameters[] = {static_cast<void*>(&args)...};
    e = cudaLaunchKernel(reinterpret_cast<const void*>(kernel), grid, block, parameters, 0,
                         static_cast<cudaStream_t>(stream));
  }
  if (e != cudaSuccess) return std::unexpected(cudaGetErrorString(e));
  return {};
}
template <int P>
Status LaunchPass(const DotArgs& a, unsigned outs, Stream stream) {
  const auto grid = [&](unsigned per) { return dim3((a.outputs + per - 1U) / per); };
  switch (outs) {
    case 1:
      if (P == 1 && a.rows == 1) return Launch(Dot<1>, grid(1), dim3(128), stream, a);
      return Launch(MultiDot<P, 1>, grid(1), dim3(128), stream, a);
    case 2:
      return Launch(MultiDot<P, 2>, grid(2), dim3(128), stream, a);
    case 4:
      if constexpr (P <= 8) return Launch(MultiDot<P, 4>, grid(4), dim3(128), stream, a);
      [[fallthrough]];
    default:
      return std::unexpected(
          "I16 outputs per block must be 1, 2 or 4 (at most 2 at 16 rows a pass)");
  }
}
template <int P>
Status LaunchPacked(const DotArgs& a, Stream stream) {
  const unsigned width = 4U * (a.weight.k / 32U);
  const unsigned group = min(kPackedOutputs, kPackedThreads / width);
  const unsigned threads = (group * width + 31U) / 32U * 32U;
  return Launch(PackedDot<P>, dim3((a.outputs + group - 1U) / group), dim3(threads), stream, a,
                group);
}
// The default schedule: the fastest on the GB10 sweep of the Q8_0 product
// shapes (benchmarks/vecq_bench.cc --i16 1 --cols 1-16, medians; D3a-g in
// docs/experiments/m35-d3a-ggml-v090, d3ag-i16-operator-sweep.json), by K
// (<= 512, <= 1024, <= 4096, more), outputs (<= 1024, <= 4096, more) and rows
// (1 to 8, 9 to 12, 13 to 16): for each class the schedule with the least
// summed time relative to each shape's fastest. Classes the sweep has no shape
// in take a neighbour's (K <= 512: its widest; K <= 1024 and few outputs: the
// next; K > 4096 and many outputs: the next).
constexpr Schedule kP1K{1, 0, true};
constexpr Schedule kP1O1{1, 1, false};
constexpr Schedule kP1O2{1, 2, false};
constexpr Schedule kP2K{2, 0, true};
constexpr Schedule kP2O1{2, 1, false};
constexpr Schedule kP2O2{2, 2, false};
constexpr Schedule kP2O4{2, 4, false};
constexpr Schedule kP4O1{4, 1, false};
constexpr Schedule kP4O2{4, 2, false};
constexpr Schedule kP8O2{8, 2, false};
constexpr Schedule kP8O4{8, 4, false};
// clang-format off
constexpr Schedule kSchedules[4][3][10] = {
    {
      {kP1O2, kP1K, kP1K, kP1K, kP2K, kP2K, kP2K, kP2K, kP2K, kP2K},
      {kP1O2, kP1K, kP1K, kP1K, kP2K, kP2K, kP2K, kP2K, kP2K, kP2K},
      {kP1O2, kP1K, kP1K, kP1K, kP2K, kP2K, kP2K, kP2K, kP2K, kP2K}},
    {
      {kP1O2, kP2O2, kP2O2, kP4O1, kP2O2, kP2O2, kP2O2, kP2O2, kP2O2, kP2O2},
      {kP1O2, kP2O2, kP2O2, kP4O1, kP2O2, kP2O2, kP2O2, kP2O2, kP2O2, kP2O2},
      {kP1O1, kP1O1, kP4O1, kP4O2, kP2O2, kP2O4, kP2O4, kP2O4, kP2O4, kP2O4}},
    {
      {kP1O1, kP2O2, kP4O1, kP4O1, kP4O2, kP4O2, kP4O2, kP4O1, kP4O2, kP4O2},
      {kP1O1, kP2O1, kP4O1, kP4O1, kP4O1, kP4O1, kP4O1, kP4O1, kP4O2, kP4O2},
      {kP1O1, kP2O1, kP4O1, kP4O1, kP2O1, kP2O1, kP4O1, kP4O1, kP4O2, kP4O2}},
    {
      {kP1O1, kP2O1, kP4O1, kP4O1, kP8O2, kP8O2, kP8O2, kP8O2, kP8O2, kP8O2},
      {kP1O1, kP2O1, kP4O1, kP4O2, kP8O2, kP8O2, kP8O2, kP8O4, kP8O2, kP8O4},
      {kP1O1, kP2O1, kP4O1, kP4O2, kP8O2, kP8O2, kP8O2, kP8O4, kP8O2, kP8O4}}};
// clang-format on
Schedule DefaultSchedule(std::uint64_t rows, std::uint64_t k, std::uint64_t outputs) {
  const unsigned kc = k <= 512 ? 0 : k <= 1024 ? 1 : k <= 4096 ? 2 : 3;
  const unsigned nc = outputs <= 1024 ? 0 : outputs <= 4096 ? 1 : 2;
  const unsigned rc = rows <= 8 ? static_cast<unsigned>(rows) - 1 : rows <= 12 ? 8 : 9;
  return kSchedules[kc][nc][rc];
}
Status LaunchDot(const DotArgs& a, std::uint64_t rows, Schedule schedule, Stream stream) {
  if (schedule.rows_per_pass == 0) schedule = DefaultSchedule(rows, a.weight.k, a.outputs);
  if (schedule.packed) {
    if (a.weight.k > 1024) return std::unexpected("packed I16 rows need K at most 1024");
    switch (schedule.rows_per_pass) {
      case 1:
        return LaunchPacked<1>(a, stream);
      case 2:
        return LaunchPacked<2>(a, stream);
      case 4:
        return LaunchPacked<4>(a, stream);
      default:
        return std::unexpected("packed I16 rows a pass must be 1, 2 or 4");
    }
  }
  if (schedule.outputs_per_block == 0) schedule.outputs_per_block = 1;
  switch (schedule.rows_per_pass) {
    case 1:
      return LaunchPass<1>(a, schedule.outputs_per_block, stream);
    case 2:
      return LaunchPass<2>(a, schedule.outputs_per_block, stream);
    case 4:
      return LaunchPass<4>(a, schedule.outputs_per_block, stream);
    case 8:
      return LaunchPass<8>(a, schedule.outputs_per_block, stream);
    case 16:
      return LaunchPass<16>(a, schedule.outputs_per_block, stream);
    default:
      return std::unexpected("I16 rows a pass must be 1, 2, 4, 8 or 16");
  }
}
std::expected<Operand, std::string> Checked(const Product& p) {
  if (DecoderOf(p.weight.format) != DecoderId::kQ8_0Blocks)
    return std::unexpected("I16 recipe requires Q8_0 blocks");
  auto w = OperandOf(p.weight);
  if (!w) return std::unexpected(w.error());
  if (w->k == 0 || w->k % 32 || p.rows == 0 || p.rows > 16 || p.outputs == 0 ||
      p.outputs > static_cast<std::uint64_t>(INT32_MAX) || p.first > w->rows ||
      p.outputs > w->rows - p.first || p.x == nullptr || p.y == nullptr ||
      reinterpret_cast<std::uintptr_t>(p.x) % 4 || reinterpret_cast<std::uintptr_t>(p.y) % 4 ||
      p.x_stride < w->k || p.y_stride < p.outputs || w->tensor_scale != nullptr)
    return std::unexpected("invalid I16 recipe geometry or strides");
  std::uint64_t x_elements = 0, y_elements = 0, extent = 0;
  if (__builtin_mul_overflow(p.rows - 1U, p.x_stride, &x_elements) ||
      __builtin_add_overflow(x_elements, static_cast<std::uint64_t>(w->k), &x_elements) ||
      __builtin_mul_overflow(x_elements, std::uint64_t{sizeof(float)}, &extent) ||
      extent > UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(p.x) ||
      __builtin_mul_overflow(p.rows - 1U, p.y_stride, &y_elements) ||
      __builtin_add_overflow(y_elements, p.outputs, &y_elements) ||
      __builtin_mul_overflow(y_elements, std::uint64_t{sizeof(float)}, &extent) ||
      extent > UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(p.y))
    return std::unexpected("I16 recipe byte extent overflow");
  const auto y_begin = reinterpret_cast<std::uintptr_t>(p.y);
  const auto y_end = y_begin + y_elements * sizeof(float);  // overflow checked above
  const auto overlaps_y = [&](const void* address, std::uint64_t count) {
    const auto at = reinterpret_cast<std::uintptr_t>(address);
    return count > UINTPTR_MAX - at || (y_begin < at + count && at < y_end);
  };
  if (overlaps_y(p.x, x_elements * sizeof(float)))
    return std::unexpected("output overlaps raw activation reads");
  for (const auto& part : p.weight.parts)
    if (overlaps_y(part.address, part.bytes))
      return std::unexpected("output overlaps immutable weights");
  return w;
}
}  // namespace
std::expected<std::uint64_t, std::string> WorkspaceBytes(const Product& p) {
  const auto w = Checked(p);
  if (!w) return std::unexpected(w.error());
  return static_cast<std::uint64_t>(w->k / 32U) * p.rows * sizeof(I16Block);
}
namespace {
std::expected<Operand, std::string> CheckedPrepared(const Product& p, const void* workspace,
                                                    std::uint64_t bytes) {
  const auto w = Checked(p);
  if (!w) return std::unexpected(w.error());
  const auto required = WorkspaceBytes(p);
  if (!required) return std::unexpected(required.error());
  if (workspace == nullptr || reinterpret_cast<std::uintptr_t>(workspace) % alignof(I16Block) ||
      bytes < *required)
    return std::unexpected("caller workspace is absent, misaligned or too small");
  const auto begin = reinterpret_cast<std::uintptr_t>(workspace);
  if (*required > UINTPTR_MAX - begin) return std::unexpected("workspace extent overflow");
  const auto end = begin + *required;
  const auto overlaps = [&](const void* address, std::uint64_t count) {
    const auto at = reinterpret_cast<std::uintptr_t>(address);
    return count > UINTPTR_MAX - at || (begin < at + count && at < end);
  };
  if (overlaps(p.x, ((p.rows - 1U) * p.x_stride + w->k) * sizeof(float)) ||
      overlaps(p.y, ((p.rows - 1U) * p.y_stride + p.outputs) * sizeof(float)))
    return std::unexpected("workspace overlaps activation or output");
  for (const auto& part : p.weight.parts)
    if (overlaps(part.address, part.bytes)) return std::unexpected("workspace overlaps weights");
  return *w;
}
}  // namespace
std::expected<std::uint64_t, std::string> WorkspaceBytes(const Input& input) {
  if (input.k == 0 || input.k > UINT32_MAX || input.k % 32 || input.rows == 0 || input.rows > 16 ||
      input.x == nullptr || reinterpret_cast<std::uintptr_t>(input.x) % alignof(float) ||
      input.stride < input.k)
    return std::unexpected("invalid raw I16 preparation geometry");
  std::uint64_t extent = 0;
  if (__builtin_mul_overflow(input.rows - 1, input.stride, &extent) ||
      __builtin_add_overflow(extent, input.k, &extent) ||
      __builtin_mul_overflow(extent, std::uint64_t{sizeof(float)}, &extent) ||
      extent > UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(input.x))
    return std::unexpected("raw I16 preparation extent overflow");
  return (input.k / 32) * input.rows * sizeof(I16Block);
}
Status RunPrepare(const Input& input, void* prepared, std::uint64_t bytes, Stream stream) {
  const auto required = WorkspaceBytes(input);
  if (!required) return std::unexpected(required.error());
  const auto at = reinterpret_cast<std::uintptr_t>(prepared);
  if (at == 0 || at % alignof(I16Block) || bytes < *required || *required > UINTPTR_MAX - at)
    return std::unexpected("I16 preparation payload is absent, unaligned, short or overflows");
  const auto x = reinterpret_cast<std::uintptr_t>(input.x);
  const auto extent = ((input.rows - 1) * input.stride + input.k) * sizeof(float);
  if (at < x + extent && x < at + *required)
    return std::unexpected("I16 preparation payload overlaps raw input");
  const auto total = (input.k / 32) * input.rows;
  return Launch(Prepare, dim3(static_cast<unsigned>((total + 7) / 8)), dim3(256), stream, input.x,
                input.stride, static_cast<unsigned>(input.k / 32),
                static_cast<unsigned>(input.rows), static_cast<I16Block*>(prepared));
}
Status RunPrepared(const Product& p, const void* workspace, std::uint64_t bytes, Stream stream,
                   Schedule schedule) {
  const auto w = CheckedPrepared(p, workspace, bytes);
  if (!w) return std::unexpected(w.error());
  const auto* prepared = static_cast<const I16Block*>(workspace);
  const DotArgs a{*w,
                  p.x,
                  prepared,
                  p.y,
                  p.x_stride,
                  p.y_stride,
                  static_cast<unsigned>(p.first),
                  static_cast<unsigned>(p.outputs),
                  static_cast<unsigned>(p.rows)};
  return LaunchDot(a, p.rows, schedule, stream);
}
template <int P>
Status LaunchGluPass(const DotGluArgs& a, unsigned outs, Stream stream) {
  const auto grid = [&](unsigned per) { return dim3((a.outputs + per - 1U) / per); };
  switch (outs) {
    case 1:
      return Launch(MultiDotGlu<P, 1>, grid(1), dim3(128), stream, a);
    case 2:
      if constexpr (P <= 8) return Launch(MultiDotGlu<P, 2>, grid(2), dim3(128), stream, a);
      return Launch(MultiDotGlu<P, 1>, grid(1), dim3(128), stream, a);
    default:
      return std::unexpected("I16 GLU outputs per block must be 1 or 2");
  }
}
Status RunPreparedGlu(const GluProduct& p, const void* workspace, std::uint64_t bytes,
                      Stream stream, Schedule schedule) {
  Product gate_p{};
  gate_p.weight = p.gate;
  gate_p.x = p.x;
  gate_p.y = p.y;
  gate_p.first = p.gate_first;
  gate_p.outputs = p.outputs;
  gate_p.rows = p.rows;
  gate_p.x_stride = p.x_stride;
  gate_p.y_stride = p.y_stride;
  const auto wg = CheckedPrepared(gate_p, workspace, bytes);
  if (!wg) return std::unexpected(wg.error());
  Product up_p = gate_p;
  up_p.weight = p.up;
  up_p.first = p.up_first;
  const auto wu = CheckedPrepared(up_p, workspace, bytes);
  if (!wu) return std::unexpected(wu.error());
  if (wg->k != wu->k) return std::unexpected("I16 GLU gate and up K mismatch");
  const bool kind_ok =
      p.glu.kind == ir::GluKind::kSwiGlu || p.glu.kind == ir::GluKind::kGeGluErf ||
      p.glu.kind == ir::GluKind::kGeGluTanh ||
      (p.glu.kind == ir::GluKind::kSwiGluClamp && std::isfinite(p.glu.limit) &&
       p.glu.limit > 0.0f) ||
      (p.glu.kind == ir::GluKind::kSwiGluSoftcap && std::isfinite(p.glu.limit) &&
       p.glu.limit > 0.0f && std::isfinite(p.glu.up_limit) && p.glu.up_limit > 0.0f);
  if (p.glu.swapped || !kind_ok) {
    return std::unexpected("I16 GLU unsupported kind or invalid limit");
  }
  const auto* prepared = static_cast<const I16Block*>(workspace);
  const DotGluArgs a{*wg,
                     *wu,
                     p.x,
                     prepared,
                     p.y,
                     p.x_stride,
                     p.y_stride,
                     static_cast<unsigned>(p.gate_first),
                     static_cast<unsigned>(p.up_first),
                     static_cast<unsigned>(p.outputs),
                     static_cast<unsigned>(p.rows),
                     static_cast<std::uint8_t>(p.glu.kind),
                     p.glu.limit,
                     p.glu.up_limit};
  const unsigned pass = schedule.rows_per_pass != 0 ? schedule.rows_per_pass
                                                    : (p.rows <= 1   ? 1U
                                                       : p.rows <= 2 ? 2U
                                                       : p.rows <= 4 ? 4U
                                                       : p.rows <= 8 ? 8U
                                                                     : 16U);
  const unsigned outs = schedule.outputs_per_block != 0 ? min(schedule.outputs_per_block, 2U) : 1U;
  switch (pass) {
    case 1:
      return LaunchGluPass<1>(a, outs, stream);
    case 2:
      return LaunchGluPass<2>(a, outs, stream);
    case 4:
      return LaunchGluPass<4>(a, outs, stream);
    case 8:
      return LaunchGluPass<8>(a, outs, stream);
    case 16:
      return LaunchGluPass<16>(a, 1U, stream);
    default:
      return std::unexpected("I16 GLU rows per pass must be 1, 2, 4, 8 or 16");
  }
}
Status Run(const Product& p, void* workspace, std::uint64_t bytes, Stream stream,
           Schedule schedule) {
  // Validate every consumer binding before preparing anything: refusal queues
  // zero work, even if the shared payload's aliases or W/Y geometry are wrong.
  const auto w = CheckedPrepared(p, workspace, bytes);
  if (!w) return std::unexpected(w.error());
  const auto status = RunPrepare({p.x, w->k, p.rows, p.x_stride}, workspace, bytes, stream);
  if (!status) return status;
  return RunPrepared(p, workspace, bytes, stream, schedule);
}
}  // namespace llmp::kernels::decode::i16
