// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Media's 1-D kernels (llmp_ops.h, I1): the direct and transposed 1-D
// convolutions and one LSTM direction, on GGML tensors. Written for
// llmpalooza from the IR's definitions (ir/op.h, op_traits.inc), not ported:
// weights are read in their stored F32, F16 or BF16 encoding through their
// element strides (D-108), activations and results are packed F32, and
// every sum is accumulated in F32.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <expected>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"

namespace llmp::kernels::ggml {
namespace {

// A weight or bias read in its stored encoding, by element strides.
struct WeightView {
  const void* data = nullptr;
  int type = 0;             // 0 F32, 1 F16, 2 BF16
  std::int64_t nb[4] = {};  // in elements
};
__device__ __forceinline__ float Read(const WeightView& w, std::int64_t at) {
  switch (w.type) {
    case 1:
      return __half2float(static_cast<const __half*>(w.data)[at]);
    case 2:
      return __bfloat162float(static_cast<const __nv_bfloat16*>(w.data)[at]);
    default:
      return static_cast<const float*>(w.data)[at];
  }
}
WeightView ViewOf(const ggml_tensor* t) {
  WeightView v;
  if (t == nullptr) return v;
  v.data = t->data;
  v.type = t->type == GGML_TYPE_F16 ? 1 : (t->type == GGML_TYPE_BF16 ? 2 : 0);
  const auto size = static_cast<std::int64_t>(ggml_type_size(t->type));
  for (int i = 0; i < 4; ++i) v.nb[i] = static_cast<std::int64_t>(t->nb[i]) / size;
  return v;
}

struct ConvShape {
  int t_in, ic, n, t_out, oc, k, icg, ocg;
  int stride, padding, output_padding, dilation;
};

// out[t, o, n] = bias[o] + Σ_{c < IC/g, k} w[k, c, o] · x[t·s + k·d - p, first + c, n].
__global__ void Conv1dDirectKernel(WeightView w, const float* __restrict__ x, WeightView bias,
                                   bool has_bias, float* __restrict__ out, ConvShape s) {
  const std::int64_t index = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(s.t_out) * s.oc * s.n;
  if (index >= total) return;
  const int t = static_cast<int>(index % s.t_out);
  const int o = static_cast<int>((index / s.t_out) % s.oc);
  const int n = static_cast<int>(index / (static_cast<std::int64_t>(s.t_out) * s.oc));
  const int first = (o / s.ocg) * s.icg;
  float sum = has_bias ? Read(bias, o * bias.nb[0]) : 0.0f;
  const int base = (t * s.stride) - s.padding;
  for (int c = 0; c < s.icg; ++c) {
    const float* row = x + ((static_cast<std::int64_t>(n) * s.ic) + first + c) * s.t_in;
    const std::int64_t wbase = (c * w.nb[1]) + (o * w.nb[2]);
    for (int k = 0; k < s.k; ++k) {
      const int at = base + (k * s.dilation);
      if (at < 0 || at >= s.t_in) continue;
      sum = fmaf(Read(w, wbase + (k * w.nb[0])), row[at], sum);
    }
  }
  out[index] = sum;
}

// out[t, o, n] = bias[o] + Σ x[j, i, n] · w[k, o % (OC/g), i] over the
// group's inputs i and the taps k with t + p - k·d = j·s, 0 <= j < T.
__global__ void ConvTranspose1dKernel(WeightView w, const float* __restrict__ x, WeightView bias,
                                      bool has_bias, float* __restrict__ out, ConvShape s) {
  const std::int64_t index = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(s.t_out) * s.oc * s.n;
  if (index >= total) return;
  const int t = static_cast<int>(index % s.t_out);
  const int o = static_cast<int>((index / s.t_out) % s.oc);
  const int n = static_cast<int>(index / (static_cast<std::int64_t>(s.t_out) * s.oc));
  const int first = (o / s.ocg) * s.icg;
  const int og = o % s.ocg;
  float sum = has_bias ? Read(bias, o * bias.nb[0]) : 0.0f;
  for (int k = 0; k < s.k; ++k) {
    const int num = t + s.padding - (k * s.dilation);
    if (num < 0 || num % s.stride != 0) continue;
    const int j = num / s.stride;
    if (j >= s.t_in) continue;
    const std::int64_t wbase = (k * w.nb[0]) + (og * w.nb[1]);
    for (int c = 0; c < s.icg; ++c) {
      const int i = first + c;
      sum = fmaf(x[((static_cast<std::int64_t>(n) * s.ic) + i) * s.t_in + j],
                 Read(w, wbase + (i * w.nb[2])), sum);
    }
  }
  out[index] = sum;
}

// The implicit-GEMM convolutions (kConv1dGemmName, kConvTranspose1dGemmName):
// out[o, col] = bias[o] + sum_r A[o, r] B[r, col] for one group and sequence,
// A the group's weights and B the input gathered on the fly, never formed.
// A block a kGemmM x kGemmN output tile; each k-step stages a kGemmK slice of
// A and B through shared memory (the next slice prefetched into registers
// while this one is multiplied); a thread holds a 4 x 8 micro-tile (4
// channels; 2 x 4 adjacent positions, 64 apart) and reads its operands as
// float4s. Accumulation is F32 FMA in reduction order.
//   Conv1d: col = t, r = c * K + k, B[r, t] = x[t * s + k * d - p, c].
//   Polyphase transposed (blockIdx.z carries the phase f): the outputs
//   t = q * s + f - p are those whose reaching taps are the k with
//   k * d = f (mod s), each at input j = q - (k * d - f) / s; col = q - q_lo,
//   r = i * taps(f) + m over the group's inputs i and the phase's taps m.
constexpr int kGemmM = 64, kGemmN = 128, kGemmK = 16, kGemmThreads = 256;

struct GemmTaps {
  int begin[kConvGemmMaxTaps + 1];  // phase f's taps: [begin[f], begin[f + 1])
  int tap[kConvGemmMaxTaps];
  int delta[kConvGemmMaxTaps];
};

__device__ __forceinline__ int PhaseLow(int padding, int phase, int stride) {
  return padding >= phase ? (padding - phase + stride - 1) / stride : 0;
}

template <bool kTransposed>
__global__ void __launch_bounds__(kGemmThreads)
    ConvGemmKernel(WeightView w, const float* __restrict__ x, WeightView bias, bool has_bias,
                   float* __restrict__ out, ConvShape s, int groups, GemmTaps taps) {
  // A's rows padded by 4 (16 bytes): the r-major stores hit 16 banks, not 2.
  __shared__ __align__(16) float as[2][kGemmK][kGemmM + 4];
  __shared__ __align__(16) float bs[2][kGemmK][kGemmN];
  int z = static_cast<int>(blockIdx.z);
  int phase = 0;
  if constexpr (kTransposed) {
    phase = z % s.stride;
    z /= s.stride;
  }
  const int g = z % groups;
  const int n = z / groups;
  const int o0 = static_cast<int>(blockIdx.y) * kGemmM;  // within the group
  const int col0 = static_cast<int>(blockIdx.x) * kGemmN;
  int reduction = 0, cols = 0, q_low = 0, tap0 = 0, ntaps = 0;
  if constexpr (kTransposed) {
    tap0 = taps.begin[phase];
    ntaps = taps.begin[phase + 1] - tap0;
    reduction = s.icg * ntaps;
    q_low = PhaseLow(s.padding, phase, s.stride);
    const int q_high = (s.t_out + s.padding - phase + s.stride - 1) / s.stride;
    cols = q_high - q_low;
  } else {
    reduction = s.icg * s.k;
    cols = s.t_out;
  }
  if (col0 >= cols) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* xg = x + ((static_cast<std::int64_t>(n) * s.ic) + (g * s.icg)) * s.t_in;
  // A loads: 16 lanes along r (contiguous for Conv1d's [K, IC/g, OC]), 16 rows.
  const int a_r = tid % kGemmK, a_o = tid / kGemmK;
  // B loads: 128 lanes along the positions, 2 rows of r.
  const int b_c = tid % kGemmN, b_r = tid / kGemmN;
  float a_next[4], b_next[8];
  const auto load = [&](int r0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int o = o0 + a_o + (16 * i);
      const int r = r0 + a_r;
      float v = 0.0f;
      if (o < s.ocg && r < reduction) {
        if constexpr (kTransposed) {
          const int c = r / ntaps, k = taps.tap[tap0 + (r % ntaps)];
          v = Read(w, (k * w.nb[0]) + (o * w.nb[1]) + ((g * s.icg) + c) * w.nb[2]);
        } else {
          const int c = r / s.k, k = r % s.k;
          v = Read(w, (k * w.nb[0]) + (c * w.nb[1]) + ((g * s.ocg) + o) * w.nb[2]);
        }
      }
      a_next[i] = v;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = r0 + b_r + (2 * i);
      const int col = col0 + b_c;
      float v = 0.0f;
      if (r < reduction && col < cols) {
        int c = 0, at = 0;
        if constexpr (kTransposed) {
          c = r / ntaps;
          at = q_low + col - taps.delta[tap0 + (r % ntaps)];
        } else {
          c = r / s.k;
          at = (col * s.stride) + ((r % s.k) * s.dilation) - s.padding;
        }
        if (at >= 0 && at < s.t_in) v = xg[(static_cast<std::int64_t>(c) * s.t_in) + at];
      }
      b_next[i] = v;
    }
  };
  const auto store = [&](int buffer) {
#pragma unroll
    for (int i = 0; i < 4; ++i) as[buffer][a_r][a_o + (16 * i)] = a_next[i];
#pragma unroll
    for (int i = 0; i < 8; ++i) bs[buffer][b_r + (2 * i)][b_c] = b_next[i];
  };
  const int ty = tid / 16, tx = tid % 16;
  float acc[4][8] = {};
  load(0);
  store(0);
  __syncthreads();
  int buffer = 0;
  for (int r0 = 0; r0 < reduction; r0 += kGemmK) {
    const bool more = r0 + kGemmK < reduction;
    if (more) load(r0 + kGemmK);
#pragma unroll
    for (int kk = 0; kk < kGemmK; ++kk) {
      const float4 a = *reinterpret_cast<const float4*>(&as[buffer][kk][ty * 4]);
      const float4 b0 = *reinterpret_cast<const float4*>(&bs[buffer][kk][tx * 4]);
      const float4 b1 = *reinterpret_cast<const float4*>(&bs[buffer][kk][64 + (tx * 4)]);
      const float av[4] = {a.x, a.y, a.z, a.w};
      const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
      }
    }
    if (more) {
      store(buffer ^ 1);
      __syncthreads();
      buffer ^= 1;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int og = o0 + (ty * 4) + i;
    if (og >= s.ocg) continue;
    const int o = (g * s.ocg) + og;
    const float b = has_bias ? Read(bias, o * bias.nb[0]) : 0.0f;
    float* row = out + ((static_cast<std::int64_t>(n) * s.oc) + o) * s.t_out;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = col0 + (tx * 4) + ((j / 4) * 64) + (j % 4);
      if (col >= cols) continue;
      int t = col;
      if constexpr (kTransposed) t = ((q_low + col) * s.stride) + phase - s.padding;
      if (t >= 0 && t < s.t_out) row[t] = acc[i][j] + b;
    }
  }
}

__device__ __forceinline__ float SigmoidF(float v) { return 1.0f / (1.0f + expf(-v)); }

// One block a sequence b: each step's z = xp[:, t, b] + w_hh · h by a warp
// a gate row (lanes over h, then a warp sum), then the cell update by a
// thread a hidden unit. Shared: h [H], c [H], z [4H].
__global__ void LstmKernel(const float* __restrict__ xp, std::int64_t xp_nb1, std::int64_t xp_nb2,
                           WeightView w, const float* __restrict__ h0, const float* __restrict__ c0,
                           float* __restrict__ out, int hidden, int steps, bool reverse) {
  extern __shared__ float shared[];
  float* h = shared;
  float* c = shared + hidden;
  float* z = shared + (2 * hidden);
  const int b = static_cast<int>(blockIdx.x);
  for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
    h[j] = h0 != nullptr ? h0[(static_cast<std::int64_t>(b) * hidden) + j] : 0.0f;
    c[j] = c0 != nullptr ? c0[(static_cast<std::int64_t>(b) * hidden) + j] : 0.0f;
  }
  __syncthreads();
  const int lane = static_cast<int>(threadIdx.x % WARP_SIZE);
  const int warp = static_cast<int>(threadIdx.x / WARP_SIZE);
  const int warps = static_cast<int>(blockDim.x / WARP_SIZE);
  const int rows = 4 * hidden;
  for (int step = 0; step < steps; ++step) {
    const int t = reverse ? steps - 1 - step : step;
    const float* gates =
        xp + (static_cast<std::int64_t>(t) * xp_nb1) + (static_cast<std::int64_t>(b) * xp_nb2);
    for (int r = warp; r < rows; r += warps) {
      float sum = 0.0f;
      const std::int64_t row = r * w.nb[1];
      for (int j = lane; j < hidden; j += WARP_SIZE) {
        sum = fmaf(Read(w, row + (j * w.nb[0])), h[j], sum);
      }
      sum = warp_reduce_sum(sum);
      if (lane == 0) z[r] = sum + gates[r];
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
      const float in = SigmoidF(z[j]);
      const float forget = SigmoidF(z[hidden + j]);
      const float cell = tanhf(z[(2 * hidden) + j]);
      const float gate = SigmoidF(z[(3 * hidden) + j]);
      const float cj = fmaf(forget, c[j], in * cell);
      c[j] = cj;
      const float hj = gate * tanhf(cj);
      h[j] = hj;
      out[((static_cast<std::int64_t>(b) * steps) + t) * hidden + j] = hj;
    }
    __syncthreads();
  }
}

ConvShape ShapeOf(const ggml_tensor* node, int stride, int padding, int output_padding,
                  int dilation, int groups) {
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* x = node->src[1];
  ConvShape s{};
  s.t_in = static_cast<int>(x->ne[0]);
  s.ic = static_cast<int>(x->ne[1]);
  s.n = static_cast<int>(x->ne[2]);
  s.t_out = static_cast<int>(node->ne[0]);
  s.oc = static_cast<int>(node->ne[1]);
  s.k = static_cast<int>(w->ne[0]);
  s.icg = s.ic / groups;
  s.ocg = s.oc / groups;
  s.stride = stride;
  s.padding = padding;
  s.output_padding = output_padding;
  s.dilation = dilation;
  return s;
}

constexpr unsigned kThreads = 256;
unsigned Blocks(const ggml_tensor* node) {
  return static_cast<unsigned>((ggml_nelements(node) + kThreads - 1) / kThreads);
}

}  // namespace

std::expected<void, KernelFailure> RunConv1dDirect(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckConv1dDirect(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ConvShape s = ShapeOf(node, LlmpOpInt(node, 0), LlmpOpInt(node, 1), 0, LlmpOpInt(node, 2),
                                LlmpOpInt(node, 3));
    Conv1dDirectKernel<<<Blocks(node), kThreads, 0, context.stream()>>>(
        ViewOf(node->src[0]), static_cast<const float*>(node->src[1]->data), ViewOf(node->src[2]),
        node->src[2] != nullptr, static_cast<float*>(node->data), s);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunConvTranspose1d(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckConvTranspose1d(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ConvShape s = ShapeOf(node, LlmpOpInt(node, 0), LlmpOpInt(node, 1), LlmpOpInt(node, 2),
                                LlmpOpInt(node, 3), LlmpOpInt(node, 4));
    ConvTranspose1dKernel<<<Blocks(node), kThreads, 0, context.stream()>>>(
        ViewOf(node->src[0]), static_cast<const float*>(node->src[1]->data), ViewOf(node->src[2]),
        node->src[2] != nullptr, static_cast<float*>(node->data), s);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunConv1dGemm(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckConv1dGemm(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const int groups = LlmpOpInt(node, 3);
    const ConvShape s =
        ShapeOf(node, LlmpOpInt(node, 0), LlmpOpInt(node, 1), 0, LlmpOpInt(node, 2), groups);
    const dim3 grid(static_cast<unsigned>((s.t_out + kGemmN - 1) / kGemmN),
                    static_cast<unsigned>((s.ocg + kGemmM - 1) / kGemmM),
                    static_cast<unsigned>(s.n * groups));
    ConvGemmKernel<false><<<grid, kGemmThreads, 0, context.stream()>>>(
        ViewOf(node->src[0]), static_cast<const float*>(node->src[1]->data), ViewOf(node->src[2]),
        node->src[2] != nullptr, static_cast<float*>(node->data), s, groups, GemmTaps{});
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunConvTranspose1dGemm(LaunchContext& launch,
                                                          ggml_tensor* node) {
  if (auto checked = CheckConvTranspose1dGemm(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const int groups = LlmpOpInt(node, 4);
    const ConvShape s = ShapeOf(node, LlmpOpInt(node, 0), LlmpOpInt(node, 1), LlmpOpInt(node, 2),
                                LlmpOpInt(node, 3), groups);
    // The taps sorted by phase (k * d mod s), each with its input offset.
    GemmTaps taps{};
    int next = 0, widest = 0;
    for (int f = 0; f < s.stride; ++f) {
      taps.begin[f] = next;
      for (int k = 0; k < s.k; ++k) {
        const std::int64_t reach = static_cast<std::int64_t>(k) * s.dilation;
        if (reach % s.stride != f) continue;
        taps.tap[next] = k;
        taps.delta[next] = static_cast<int>((reach - f) / s.stride);
        ++next;
      }
      // The phase's output count, as the kernel computes it.
      const int low = s.padding >= f ? (s.padding - f + s.stride - 1) / s.stride : 0;
      const int high = (s.t_out + s.padding - f + s.stride - 1) / s.stride;
      widest = std::max(widest, high - low);
    }
    taps.begin[s.stride] = next;
    const dim3 grid(static_cast<unsigned>((std::max(widest, 1) + kGemmN - 1) / kGemmN),
                    static_cast<unsigned>((s.ocg + kGemmM - 1) / kGemmM),
                    static_cast<unsigned>(s.n * groups * s.stride));
    ConvGemmKernel<true><<<grid, kGemmThreads, 0, context.stream()>>>(
        ViewOf(node->src[0]), static_cast<const float*>(node->src[1]->data), ViewOf(node->src[2]),
        node->src[2] != nullptr, static_cast<float*>(node->data), s, groups, taps);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunLstm(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckLstm(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* xp = node->src[0];
    const int hidden = static_cast<int>(node->ne[0]);
    const unsigned threads = hidden >= 256 ? 512U : 256U;
    const std::size_t shared = sizeof(float) * 6U * static_cast<std::size_t>(hidden);
    if (shared > 48U * 1024U) {
      CUDA_CHECK(cudaFuncSetAttribute(LstmKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(shared)));
    }
    LstmKernel<<<static_cast<unsigned>(node->ne[2]), threads, shared, context.stream()>>>(
        static_cast<const float*>(xp->data), static_cast<std::int64_t>(xp->nb[1] / sizeof(float)),
        static_cast<std::int64_t>(xp->nb[2] / sizeof(float)), ViewOf(node->src[1]),
        node->src[2] != nullptr ? static_cast<const float*>(node->src[2]->data) : nullptr,
        node->src[3] != nullptr ? static_cast<const float*>(node->src[3]->data) : nullptr,
        static_cast<float*>(node->data), hidden, static_cast<int>(xp->ne[1]),
        LlmpOpInt(node, 0) != 0);
    CUDA_CHECK(cudaGetLastError());
  });
}

}  // namespace llmp::kernels::ggml
