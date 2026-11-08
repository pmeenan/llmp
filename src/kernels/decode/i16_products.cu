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
// Exact bounded eight-byte payload load. q is two-byte aligned; floor(q/4)
// is q or q-2 (inside its own Q8 block). Last ushort ends at q+7.
__device__ int2 WeightWords(const std::uint8_t* q) {
  const auto address = reinterpret_cast<std::uintptr_t>(q);
  const auto* base = reinterpret_cast<const std::uint32_t*>(address & ~std::uintptr_t{3});
  const auto a = __ldg(base), b = __ldg(base + 1);
  const std::uint32_t tail = __ldg(reinterpret_cast<const unsigned short*>(q + 6));
  const unsigned shift = static_cast<unsigned>((address & 2U) * 8U);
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
__device__ void PrefetchWeight(const DotArgs& a, unsigned row, unsigned kb) {
  const auto* at = a.weight.data + static_cast<std::uint64_t>(row) * a.weight.row_bytes +
                   static_cast<std::uint64_t>(kb) * 34U + 2U;
  asm volatile("prefetch.global.L2 [%0];" : : "l"(at));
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
    const float dw =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(block))));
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
template <int Cols>
__global__ __launch_bounds__(128, 1) void PairDot(const DotArgs a) {
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U, warp = tid >> 5U;
  const unsigned n = 2U * blockIdx.x;
  if (n >= a.outputs) return;
  const unsigned blocks = a.weight.k / 32U;
  const unsigned word = 2U * (tid & 3U);
#pragma unroll
  for (unsigned output = 0; output < 2; ++output)
    if (n + output < a.outputs && tid / 4U < blocks)
      PrefetchWeight(a, a.first + n + output, tid / 4U);
  Wait();
  float acc[Cols][2] = {};
  for (unsigned kb = tid / 4U; kb < blocks; kb += 32U) {
    float dw[2] = {};
    int2 weights[2] = {};
#pragma unroll
    for (unsigned output = 0; output < 2; ++output) {
      if (n + output < a.outputs) {
        if (kb + 64U < blocks) PrefetchWeight(a, a.first + n + output, kb + 64U);
        const auto* block = a.weight.data +
                            static_cast<std::uint64_t>(a.first + n + output) * a.weight.row_bytes +
                            static_cast<std::uint64_t>(kb) * 34U;
        dw[output] =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(block))));
        weights[output] = WeightWords(block + 2U + 4U * word);
      }
    }
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<unsigned>(t) < a.rows) {
        const auto& b = a.prepared[static_cast<std::uint64_t>(t) * blocks + kb];
        const float d = b.d;
        if (d < 0.0f) {
#pragma unroll 1
          for (unsigned i = 0; i < 8; ++i) {
            const float value =
                a.x[static_cast<std::uint64_t>(t) * a.x_pitch + kb * 32U + word * 4U + i];
#pragma unroll
            for (unsigned output = 0; output < 2; ++output) {
              if (n + output < a.outputs) {
                const unsigned packed =
                    static_cast<unsigned>(i < 4 ? weights[output].x : weights[output].y);
                const auto q = static_cast<std::int8_t>((packed >> (8U * (i & 3U))) & 255U);
                const float decoded = dw[output] * static_cast<float>(q);
                acc[t][output] = fmaf(decoded, value, acc[t][output]);
              }
            }
          }
        } else {
          const int2 high = __ldg(reinterpret_cast<const int2*>(b.hi + word));
          const int2 low = __ldg(reinterpret_cast<const int2*>(b.lo + word));
#pragma unroll
          for (unsigned output = 0; output < 2; ++output) {
            if (n + output < a.outputs) {
              int hi_sum = __dp4a(weights[output].x, high.x, 0);
              hi_sum = __dp4a(weights[output].y, high.y, hi_sum);
              int lo_sum = __dp4a(weights[output].x, low.x, 0);
              lo_sum = __dp4a(weights[output].y, low.y, lo_sum);
              const int combined = 256 * hi_sum + lo_sum;
              const float dot = d * static_cast<float>(combined);
              acc[t][output] = fmaf(dw[output], dot, acc[t][output]);
            }
          }
        }
      }
    }
  }
  Signal();
  __shared__ float partial[3][Cols][2][32];
  if (warp > 0) {
#pragma unroll
    for (int t = 0; t < Cols; ++t)
#pragma unroll
      for (unsigned output = 0; output < 2; ++output)
        partial[warp - 1U][t][output][lane] = acc[t][output];
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<unsigned>(t) < a.rows) {
#pragma unroll
        for (unsigned output = 0; output < 2; ++output) {
          if (n + output < a.outputs) {
#pragma unroll
            for (int w = 0; w < 3; ++w) acc[t][output] += partial[w][t][output][lane];
            const float sum = WarpSum(acc[t][output]);
            if (lane == 0) a.y[static_cast<std::uint64_t>(t) * a.y_pitch + n + output] = sum;
          }
        }
      }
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
Status RunPrepared(const Product& p, const void* workspace, std::uint64_t bytes, Stream stream) {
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
  if (p.rows <= 1) return Launch(Dot<1>, dim3(a.outputs), dim3(128), stream, a);
  if (p.rows <= 2) return Launch(PairDot<2>, dim3((a.outputs + 1U) / 2U), dim3(128), stream, a);
  if (p.rows <= 4) return Launch(PairDot<4>, dim3((a.outputs + 1U) / 2U), dim3(128), stream, a);
  if (p.rows <= 8) return Launch(PairDot<8>, dim3((a.outputs + 1U) / 2U), dim3(128), stream, a);
  return Launch(PairDot<16>, dim3((a.outputs + 1U) / 2U), dim3(128), stream, a);
}
Status Run(const Product& p, void* workspace, std::uint64_t bytes, Stream stream) {
  // Validate every consumer binding before preparing anything: refusal queues
  // zero work, even if the shared payload's aliases or W/Y geometry are wrong.
  const auto w = CheckedPrepared(p, workspace, bytes);
  if (!w) return std::unexpected(w.error());
  const auto status = RunPrepare({p.x, w->k, p.rows, p.x_stride}, workspace, bytes, stream);
  if (!status) return status;
  return RunPrepared(p, workspace, bytes, stream);
}
}  // namespace llmp::kernels::decode::i16
