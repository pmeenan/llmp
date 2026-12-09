// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Media's 1-D kernels (llmp_ops.h, I1): the direct and transposed 1-D
// convolutions and one LSTM direction, on GGML tensors. Written for
// llmpalooza from the IR's definitions (ir/op.h, op_traits.inc), not ported:
// weights are read in their stored F32, F16 or BF16 encoding through their
// element strides (D-108), activations and results are packed F32, and
// every sum is accumulated in F32.

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <expected>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/device/cuda_smem_cache.cuh"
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
constexpr int kGemmM = 64, kGemmN = 128, kGemmK = 8, kGemmThreads = 128;

struct GemmTaps {
  int begin[kConvGemmMaxTaps + 1];  // phase f's taps: [begin[f], begin[f + 1])
  int tap[kConvGemmMaxTaps];
  int delta[kConvGemmMaxTaps];
};

__device__ __forceinline__ int PhaseLow(int padding, int phase, int stride) {
  return padding >= phase ? (padding - phase + stride - 1) / stride : 0;
}

template <bool kTransposed, int kTileM>
__global__ void __launch_bounds__((kTileM == 128 ? 256 : 128), 2)
    ConvGemmKernel(WeightView w, const float* __restrict__ x, WeightView bias, bool has_bias,
                   float* __restrict__ out, ConvShape s, int groups, GemmTaps taps) {
  constexpr int kAO_Stride = kTileM / 4;   // 16 for M=64, 32 for M=128
  constexpr int kB_Rows = kTileM == 128 ? 4 : 8;
  constexpr int kA1_Off = kTileM / 2;      // 32 for M=64, 64 for M=128
  // A's rows padded by 4 (16 bytes): the r-major stores hit 16 banks, not 2.
  __shared__ __align__(16) float as[2][kGemmK][kTileM + 4];
  __shared__ __align__(16) float bs[2][kGemmK][kGemmN];
  int z = static_cast<int>(blockIdx.z);
  int phase = 0;
  if constexpr (kTransposed) {
    phase = z % s.stride;
    z /= s.stride;
  }
  const int g = z % groups;
  const int n = z / groups;
  const int o0 = static_cast<int>(blockIdx.y) * kTileM;  // within the group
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
  // A loads: 8 lanes along r (contiguous for Conv1d's [K, IC/g, OC]), kAO_Stride rows x 4.
  const int a_r = tid % kGemmK, a_o = tid / kGemmK;
  // B loads: 128 lanes along the positions, (1 or 2) halves x kB_Rows.
  const int b_c = tid % kGemmN;
  const int b_k0 = (tid / kGemmN) * kB_Rows;
  const int col = col0 + b_c;
  const bool col_valid = col < cols;
  const int step_mod = max(kTransposed ? ntaps : s.k, 1);
  const int step_c = kGemmK / step_mod;
  const int step_k = kGemmK % step_mod;
  const bool w_f32 = w.type == 0;
  const float* __restrict__ w_f32_ptr = w_f32 ? static_cast<const float*>(w.data) : nullptr;
  const std::int64_t w_nb0 = w.nb[0];
  const std::int64_t w_nb1 = w.nb[1];
  const std::int64_t w_nb2 = w.nb[2];
  // Fast float4 weight load path when weights are contiguous F32 [K, IC/g, OC]
  // with 16-byte aligned rows (1 float4 LDG per thread instead of 4 scalar LDGs).
  const bool a_vec4 = !kTransposed && w_f32 && w_nb0 == 1 && w_nb1 == s.k && (w_nb2 % 4) == 0 &&
                      (reinterpret_cast<std::uintptr_t>(w_f32_ptr) % 16U) == 0U;
  const int a_vec_o = tid / 2;        // 0..kTileM-1
  const int a_vec_r = (tid & 1) * 4;  // 0 or 4
  const int a_vec_og = o0 + a_vec_o;
  const bool a_vec_valid = a_vec_og < s.ocg;
  const float* __restrict__ a_vec_row =
      a_vec4 && a_vec_valid ? (w_f32_ptr + (((g * s.ocg) + a_vec_og) * w_nb2)) : nullptr;
  const bool b_in_bounds =
      !kTransposed && col_valid && ((col * s.stride) - s.padding >= 0) &&
      ((col * s.stride) + ((s.k - 1) * s.dilation) - s.padding < s.t_in);
  const int b_base_t = (col * s.stride) - s.padding;
  int a_cur_c = a_r / step_mod;
  int a_cur_k = a_r % step_mod;
  int b_cur_c = b_k0 / step_mod;
  int b_cur_k = b_k0 % step_mod;
  float a_next[4], b_next[kB_Rows];
  const auto load = [&](int r0) {
    if (a_vec4 && (r0 + kGemmK <= reduction)) {
      if (a_vec_valid) {
        const float4 v = *reinterpret_cast<const float4*>(a_vec_row + r0 + a_vec_r);
        a_next[0] = v.x;
        a_next[1] = v.y;
        a_next[2] = v.z;
        a_next[3] = v.w;
      } else {
        a_next[0] = a_next[1] = a_next[2] = a_next[3] = 0.0f;
      }
      a_cur_c += step_c;
      a_cur_k += step_k;
      if (a_cur_k >= step_mod) {
        a_cur_k -= step_mod;
        ++a_cur_c;
      }
    } else {
      const int ar = r0 + a_r;
      const int ac = a_cur_c;
      const int ak = kTransposed ? (ar < reduction ? taps.tap[tap0 + a_cur_k] : 0) : a_cur_k;
      if (ar < reduction) {
        if constexpr (kTransposed) {
          const std::int64_t base_off = (ak * w_nb0) + (((g * s.icg) + ac) * w_nb2);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int o = o0 + a_o + (kAO_Stride * i);
            if (o < s.ocg) {
              const std::int64_t off = base_off + (o * w_nb1);
              a_next[i] = w_f32 ? w_f32_ptr[off] : Read(w, off);
            } else {
              a_next[i] = 0.0f;
            }
          }
        } else {
          const std::int64_t base_off = (ak * w_nb0) + (ac * w_nb1) + ((g * s.ocg) * w_nb2);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int o = o0 + a_o + (kAO_Stride * i);
            if (o < s.ocg) {
              const std::int64_t off = base_off + (o * w_nb2);
              a_next[i] = w_f32 ? w_f32_ptr[off] : Read(w, off);
            } else {
              a_next[i] = 0.0f;
            }
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) a_next[i] = 0.0f;
      }
      a_cur_c += step_c;
      a_cur_k += step_k;
      if (a_cur_k >= step_mod) {
        a_cur_k -= step_mod;
        ++a_cur_c;
      }
    }
    int bc = b_cur_c;
    int bk = b_cur_k;
    if (!kTransposed && b_in_bounds && (r0 + kGemmK <= reduction)) {
      const float* b_row = xg + (static_cast<std::int64_t>(bc) * s.t_in) + b_base_t;
#pragma unroll
      for (int i = 0; i < kB_Rows; ++i) {
        b_next[i] = b_row[bk * s.dilation];
        if (++bk == step_mod) {
          bk = 0;
          b_row += s.t_in;
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < kB_Rows; ++i) {
        const int r = r0 + b_k0 + i;
        float v = 0.0f;
        if (r < reduction && col_valid) {
          int at = 0;
          if constexpr (kTransposed) {
            at = q_low + col - taps.delta[tap0 + bk];
          } else {
            at = b_base_t + (bk * s.dilation);
          }
          if (at >= 0 && at < s.t_in) v = xg[(static_cast<std::int64_t>(bc) * s.t_in) + at];
        }
        b_next[i] = v;
        if (++bk == step_mod) {
          bk = 0;
          ++bc;
        }
      }
    }
    b_cur_c += step_c;
    b_cur_k += step_k;
    if (b_cur_k >= step_mod) {
      b_cur_k -= step_mod;
      ++b_cur_c;
    }
  };
  const auto store = [&](int buffer, int r0) {
    if (a_vec4 && (r0 + kGemmK <= reduction)) {
#pragma unroll
      for (int i = 0; i < 4; ++i) as[buffer][a_vec_r + i][a_vec_o] = a_next[i];
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) as[buffer][a_r][a_o + (kAO_Stride * i)] = a_next[i];
    }
#pragma unroll
    for (int i = 0; i < kB_Rows; ++i) bs[buffer][b_k0 + i][b_c] = b_next[i];
  };
  const int ty = tid / 16, tx = tid % 16;
  float acc[8][8] = {};
  if (reduction > 0) {
    load(0);
    store(0, 0);
    __syncthreads();
  }
  int buffer = 0;
  for (int r0 = 0; r0 < reduction; r0 += kGemmK) {
    const bool more = r0 + kGemmK < reduction;
    if (more) load(r0 + kGemmK);
#pragma unroll
    for (int kk = 0; kk < kGemmK; ++kk) {
      const float4 a0 = *reinterpret_cast<const float4*>(&as[buffer][kk][ty * 4]);
      const float4 a1 = *reinterpret_cast<const float4*>(&as[buffer][kk][kA1_Off + (ty * 4)]);
      const float4 b0 = *reinterpret_cast<const float4*>(&bs[buffer][kk][tx * 4]);
      const float4 b1 = *reinterpret_cast<const float4*>(&bs[buffer][kk][64 + (tx * 4)]);
      const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
      }
    }
    if (more) {
      store(buffer ^ 1, r0 + kGemmK);
      __syncthreads();
      buffer ^= 1;
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int og = o0 + (ty * 4) + ((i / 4) * kA1_Off) + (i % 4);
    if (og >= s.ocg) continue;
    const int o = (g * s.ocg) + og;
    const float b = has_bias ? Read(bias, o * bias.nb[0]) : 0.0f;
    float* row = out + ((static_cast<std::int64_t>(n) * s.oc) + o) * s.t_out;
    if constexpr (!kTransposed) {
      const int c0 = col0 + (tx * 4);
      const int c1 = c0 + 64;
      if (c0 + 3 < cols && (reinterpret_cast<std::uintptr_t>(row + c0) % 16U) == 0U) {
        *reinterpret_cast<float4*>(row + c0) =
            make_float4(acc[i][0] + b, acc[i][1] + b, acc[i][2] + b, acc[i][3] + b);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (c0 + j < cols) row[c0 + j] = acc[i][j] + b;
        }
      }
      if (c1 + 3 < cols && (reinterpret_cast<std::uintptr_t>(row + c1) % 16U) == 0U) {
        *reinterpret_cast<float4*>(row + c1) =
            make_float4(acc[i][4] + b, acc[i][5] + b, acc[i][6] + b, acc[i][7] + b);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (c1 + j < cols) row[c1 + j] = acc[i][4 + j] + b;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = col0 + (tx * 4) + ((j / 4) * 64) + (j % 4);
        if (col >= cols) continue;
        const int t = ((q_low + col) * s.stride) + phase - s.padding;
        if (t >= 0 && t < s.t_out) row[t] = acc[i][j] + b;
      }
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

// Multi-block cooperative LSTM kernel for small batch sizes (B=1..4) and
// hidden >= 64: splits the hidden units across `blocks_per_seq` blocks so
// all SMs read w_hh in parallel (using float4 loads for contiguous F32),
// keeping each block's slice of `c` in shared memory with zero extra global
// scratch and synchronizing `h` through `out` via grid.sync().
__global__ void LstmCoopKernel(const float* __restrict__ xp, std::int64_t xp_nb1,
                               std::int64_t xp_nb2, WeightView w, const float* __restrict__ h0,
                               const float* __restrict__ c0, float* __restrict__ out, int hidden,
                               int steps, bool reverse, int blocks_per_seq) {
  namespace cg = cooperative_groups;
  cg::grid_group grid = cg::this_grid();
  const int b = static_cast<int>(blockIdx.y);
  const int bx = static_cast<int>(blockIdx.x);
  const int chunk = (hidden + blocks_per_seq - 1) / blocks_per_seq;
  const int j_begin = bx * chunk;
  const int j_end = min(j_begin + chunk, hidden);
  const int local_n = max(j_end - j_begin, 0);

  extern __shared__ float shared[];
  float* h_smem = shared;
  float* c_local = h_smem + hidden;
  float* z_local = c_local + chunk;

  for (int lj = static_cast<int>(threadIdx.x); lj < local_n; lj += static_cast<int>(blockDim.x)) {
    const int j = j_begin + lj;
    c_local[lj] = c0 != nullptr ? c0[(static_cast<std::int64_t>(b) * hidden) + j] : 0.0f;
  }
  const int lane = static_cast<int>(threadIdx.x % WARP_SIZE);
  const int warp = static_cast<int>(threadIdx.x / WARP_SIZE);
  const int warps = static_cast<int>(blockDim.x / WARP_SIZE);
  const bool f32_vec4 = w.type == 0 && w.nb[0] == 1 && (hidden % 4) == 0 &&
                        (w.nb[1] % 4) == 0 &&
                        (reinterpret_cast<std::uintptr_t>(w.data) % 16U) == 0U;
  const float4* __restrict__ w_f4 =
      f32_vec4 ? reinterpret_cast<const float4*>(w.data) : nullptr;
  const int h4 = hidden / 4;
  const std::int64_t w_nb1_f4 = w.nb[1] / 4;
  float* __restrict__ out_b = out + (static_cast<std::int64_t>(b) * steps * hidden);

  for (int step = 0; step < steps; ++step) {
    const int t = reverse ? steps - 1 - step : step;
    if (step == 0) {
      for (int j = static_cast<int>(threadIdx.x); j < hidden; j += static_cast<int>(blockDim.x)) {
        h_smem[j] = h0 != nullptr ? h0[(static_cast<std::int64_t>(b) * hidden) + j] : 0.0f;
      }
    } else {
      const int prev_t = reverse ? steps - step : step - 1;
      const float* __restrict__ prev_h = out_b + (static_cast<std::int64_t>(prev_t) * hidden);
      for (int j = static_cast<int>(threadIdx.x); j < hidden; j += static_cast<int>(blockDim.x)) {
        h_smem[j] = prev_h[j];
      }
    }
    __syncthreads();

    const float* __restrict__ gates =
        xp + (static_cast<std::int64_t>(t) * xp_nb1) + (static_cast<std::int64_t>(b) * xp_nb2);
    const float4* __restrict__ h_f4 = reinterpret_cast<const float4*>(h_smem);
    const int total_rows = 4 * local_n;
    for (int r_idx = warp; r_idx < total_rows; r_idx += warps) {
      const int gate = r_idx / local_n;
      const int lj = r_idx % local_n;
      const int r = (gate * hidden) + j_begin + lj;
      float sum = 0.0f;
      if (f32_vec4) {
        const float4* __restrict__ wrow = w_f4 + (static_cast<std::int64_t>(r) * w_nb1_f4);
        for (int j4 = lane; j4 < h4; j4 += WARP_SIZE) {
          const float4 wv = wrow[j4];
          const float4 hv = h_f4[j4];
          sum = fmaf(wv.x, hv.x, sum);
          sum = fmaf(wv.y, hv.y, sum);
          sum = fmaf(wv.z, hv.z, sum);
          sum = fmaf(wv.w, hv.w, sum);
        }
      } else {
        const std::int64_t row = static_cast<std::int64_t>(r) * w.nb[1];
        for (int j = lane; j < hidden; j += WARP_SIZE) {
          sum = fmaf(Read(w, row + (j * w.nb[0])), h_smem[j], sum);
        }
      }
      sum = warp_reduce_sum(sum);
      if (lane == 0) z_local[r_idx] = sum + gates[r];
    }
    __syncthreads();

    float* __restrict__ cur_h = out_b + (static_cast<std::int64_t>(t) * hidden);
    for (int lj = static_cast<int>(threadIdx.x); lj < local_n; lj += static_cast<int>(blockDim.x)) {
      const float in = SigmoidF(z_local[lj]);
      const float forget = SigmoidF(z_local[local_n + lj]);
      const float cell = tanhf(z_local[(2 * local_n) + lj]);
      const float ogate = SigmoidF(z_local[(3 * local_n) + lj]);
      const float cj = fmaf(forget, c_local[lj], in * cell);
      c_local[lj] = cj;
      cur_h[j_begin + lj] = ogate * tanhf(cj);
    }
    if (step + 1 < steps) grid.sync();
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
    const int gx = (s.t_out + kGemmN - 1) / kGemmN;
    const int gy128 = (s.ocg + 127) / 128;
    const std::int64_t tiles128 = static_cast<std::int64_t>(gx) * gy128 * s.n * groups;
    if (s.ocg > 64 && tiles128 >= 32) {
      const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy128),
                      static_cast<unsigned>(s.n * groups));
      ConvGemmKernel<false, 128><<<grid, 256U, 0, context.stream()>>>(
          ViewOf(node->src[0]), static_cast<const float*>(node->src[1]->data), ViewOf(node->src[2]),
          node->src[2] != nullptr, static_cast<float*>(node->data), s, groups, GemmTaps{});
    } else {
      const dim3 grid(static_cast<unsigned>(gx),
                      static_cast<unsigned>((s.ocg + kGemmM - 1) / kGemmM),
                      static_cast<unsigned>(s.n * groups));
      ConvGemmKernel<false, 64><<<grid, kGemmThreads, 0, context.stream()>>>(
          ViewOf(node->src[0]), static_cast<const float*>(node->src[1]->data), ViewOf(node->src[2]),
          node->src[2] != nullptr, static_cast<float*>(node->data), s, groups, GemmTaps{});
    }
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
    ConvGemmKernel<true, 64><<<grid, kGemmThreads, 0, context.stream()>>>(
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
    const int batch = static_cast<int>(node->ne[2]);
    const int steps = static_cast<int>(xp->ne[1]);
    const int reverse = LlmpOpInt(node, 0) != 0 ? 1 : 0;
    const float* xp_data = static_cast<const float*>(xp->data);
    const std::int64_t xp_nb1 = static_cast<std::int64_t>(xp->nb[1] / sizeof(float));
    const std::int64_t xp_nb2 = static_cast<std::int64_t>(xp->nb[2] / sizeof(float));
    WeightView w_view = ViewOf(node->src[1]);
    const float* h0 =
        node->src[2] != nullptr ? static_cast<const float*>(node->src[2]->data) : nullptr;
    const float* c0 =
        node->src[3] != nullptr ? static_cast<const float*>(node->src[3]->data) : nullptr;
    float* out_data = static_cast<float*>(node->data);

    // For small batches with hidden >= 64, spread the 4*H gate dot products
    // across SMs via cooperative launch so w_hh is read in parallel.
    if (batch <= 4 && hidden >= 64 && steps > 1) {
      int dev = 0;
      int coop = 0;
      int sms = 0;
      int max_smem = 0;
      if (cudaGetDevice(&dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess &&
          coop != 0 &&
          cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
          sms >= 4 &&
          cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlock, dev) ==
              cudaSuccess &&
          max_smem > 0) {
        constexpr unsigned kCoopThreads = 256U;
        const int max_blocks_per_seq = std::min(hidden / 4, sms / batch);
        if (max_blocks_per_seq >= 2) {
          int blocks_per_seq = max_blocks_per_seq;
          // Prefer a divisor of hidden for balanced chunks when possible.
          for (int g = max_blocks_per_seq; g >= 2; --g) {
            if (hidden % g == 0) {
              blocks_per_seq = g;
              break;
            }
          }
          const int chunk = (hidden + blocks_per_seq - 1) / blocks_per_seq;
          const std::size_t coop_smem =
              sizeof(float) * static_cast<std::size_t>(hidden + (5 * chunk));
          int active_per_sm = 0;
          if (coop_smem <= static_cast<std::size_t>(max_smem) &&
              cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_per_sm, LstmCoopKernel,
                                                            kCoopThreads, coop_smem) ==
                  cudaSuccess &&
              active_per_sm * sms >= blocks_per_seq * batch) {
            const dim3 grid(static_cast<unsigned>(blocks_per_seq), static_cast<unsigned>(batch), 1);
            const dim3 block(kCoopThreads, 1, 1);
            bool rev_bool = reverse != 0;
            int h_arg = hidden;
            int s_arg = steps;
            int bps_arg = blocks_per_seq;
            std::int64_t nb1_arg = xp_nb1;
            std::int64_t nb2_arg = xp_nb2;
            void* args[] = {&xp_data, &nb1_arg, &nb2_arg, &w_view,  &h0,     &c0,
                            &out_data, &h_arg,  &s_arg,   &rev_bool, &bps_arg};
            CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(LstmCoopKernel),
                                                   grid, block, args, coop_smem, context.stream()));
            return;
          }
        }
      }
    }

    const unsigned threads = hidden >= 256 ? 512U : 256U;
    const std::size_t shared = sizeof(float) * 6U * static_cast<std::size_t>(hidden);
    if (shared > 48U * 1024U) {
      static device::PerDeviceMaxSmem smem_cache;
      CUDA_CHECK(smem_cache.Ensure(context.device, LstmKernel, static_cast<int>(shared)));
    }
    LstmKernel<<<static_cast<unsigned>(batch), threads, shared, context.stream()>>>(
        xp_data, xp_nb1, xp_nb2, w_view, h0, c0, out_data, hidden, steps, reverse != 0);
    CUDA_CHECK(cudaGetLastError());
  });
}

namespace {

__device__ __forceinline__ double WarpReduceSumD(double v) {
#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffU, v, offset);
  }
  return v;
}

__global__ void InstanceNormAffineKernel(const float* __restrict__ x, const float* __restrict__ gb,
                                         float* __restrict__ out, int t_len, int channels,
                                         float eps, float gamma_bias) {
  constexpr int kWarps = 8;  // 256 threads
  __shared__ double warp_sum[kWarps];
  __shared__ double warp_sq[kWarps];
  __shared__ float s_mean;
  __shared__ float s_scale;
  __shared__ float s_beta;

  const int row_idx = static_cast<int>(blockIdx.x);
  const int c = row_idx % channels;
  const float* __restrict__ row = x + (static_cast<std::int64_t>(row_idx) * t_len);
  float* __restrict__ out_row = out + (static_cast<std::int64_t>(row_idx) * t_len);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % WARP_SIZE;
  const int warp = tid / WARP_SIZE;

  const bool vec4 = (t_len % 4) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(row) % 16U) == 0U &&
                    (reinterpret_cast<std::uintptr_t>(out_row) % 16U) == 0U;
  const int t4 = t_len / 4;

  // Pass 1: shifted float mean and sum-of-squares (avoiding 1/64-rate FP64
  // per-element arithmetic on consumer/workstation GPUs while eliminating
  // catastrophic cancellation via m0 shift; final 8-warp reduction in double).
  const float m0 = t_len > 0 ? row[0] : 0.0f;
  float sum = 0.0f;
  float sq = 0.0f;
  if (vec4) {
    const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row);
    for (int i = tid; i < t4; i += static_cast<int>(blockDim.x)) {
      const float4 v = r4[i];
      const float d0 = v.x - m0;
      const float d1 = v.y - m0;
      const float d2 = v.z - m0;
      const float d3 = v.w - m0;
      sum += (d0 + d1) + (d2 + d3);
      sq = fmaf(d0, d0, sq);
      sq = fmaf(d1, d1, sq);
      sq = fmaf(d2, d2, sq);
      sq = fmaf(d3, d3, sq);
    }
  } else {
    for (int i = tid; i < t_len; i += static_cast<int>(blockDim.x)) {
      const float d = row[i] - m0;
      sum += d;
      sq = fmaf(d, d, sq);
    }
  }
  double dsum = WarpReduceSumD(static_cast<double>(sum));
  double dsq = WarpReduceSumD(static_cast<double>(sq));
  if (lane == 0) {
    warp_sum[warp] = dsum;
    warp_sq[warp] = dsq;
  }
  __syncthreads();
  if (warp == 0) {
    double ts = lane < kWarps ? warp_sum[lane] : 0.0;
    double tq = lane < kWarps ? warp_sq[lane] : 0.0;
    ts = WarpReduceSumD(ts);
    tq = WarpReduceSumD(tq);
    if (lane == 0) {
      const double inv_n = 1.0 / static_cast<double>(t_len);
      const double dmean = ts * inv_n;
      const double mean = static_cast<double>(m0) + dmean;
      const double var = fmax((tq * inv_n) - (dmean * dmean), 0.0);
      const float inv_std = rsqrtf(static_cast<float>(var) + eps);
      const float scale = (gamma_bias + gb[c]) * inv_std;
      s_mean = static_cast<float>(mean);
      s_scale = scale;
      s_beta = gb[channels + c];
    }
  }
  __syncthreads();
  const float mean = s_mean;
  const float scale = s_scale;
  const float beta = s_beta;

  // Pass 2: center x first so large-mean constant channels preserve beta.
  if (vec4) {
    const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row);
    float4* __restrict__ o4 = reinterpret_cast<float4*>(out_row);
    for (int i = tid; i < t4; i += static_cast<int>(blockDim.x)) {
      const float4 v = r4[i];
      o4[i] = make_float4(fmaf(v.x - mean, scale, beta), fmaf(v.y - mean, scale, beta),
                          fmaf(v.z - mean, scale, beta), fmaf(v.w - mean, scale, beta));
    }
  } else {
    for (int i = tid; i < t_len; i += static_cast<int>(blockDim.x)) {
      out_row[i] = fmaf(row[i] - mean, scale, beta);
    }
  }
}

__global__ void SnakeAlphaKernel(const float* __restrict__ x, const float* __restrict__ alpha,
                                 float* __restrict__ out, std::int64_t plane, int channels) {
  const int row_idx = static_cast<int>(blockIdx.y);
  const int c = row_idx % channels;
  const float a = alpha[c];
  const float inv_a = 1.0f / a;
  const float* __restrict__ row = x + (static_cast<std::int64_t>(row_idx) * plane);
  float* __restrict__ out_row = out + (static_cast<std::int64_t>(row_idx) * plane);
  const bool vec4 = (plane % 4) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(row) % 16U) == 0U &&
                    (reinterpret_cast<std::uintptr_t>(out_row) % 16U) == 0U;
  const std::int64_t idx = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (vec4) {
    const std::int64_t p4 = plane / 4;
    if (idx >= p4) return;
    const float4 v = reinterpret_cast<const float4*>(row)[idx];
    const float s0 = sinf(v.x * a);
    const float s1 = sinf(v.y * a);
    const float s2 = sinf(v.z * a);
    const float s3 = sinf(v.w * a);
    reinterpret_cast<float4*>(out_row)[idx] = make_float4(
        fmaf(s0 * s0, inv_a, v.x), fmaf(s1 * s1, inv_a, v.y),
        fmaf(s2 * s2, inv_a, v.z), fmaf(s3 * s3, inv_a, v.w));
  } else {
    if (idx >= plane) return;
    const float xv = row[idx];
    const float s = sinf(xv * a);
    out_row[idx] = fmaf(s * s, inv_a, xv);
  }
}

__global__ void SnakeBetaKernel(const float* __restrict__ x, const float* __restrict__ alpha,
                                const float* __restrict__ beta, float* __restrict__ out,
                                std::int64_t plane, int channels) {
  const int row_idx = static_cast<int>(blockIdx.y);
  const int c = row_idx % channels;
  const float a = expf(alpha[c]);
  const float inv_b = 1.0f / (expf(beta[c]) + 1.0e-9f);
  const float* __restrict__ row = x + (static_cast<std::int64_t>(row_idx) * plane);
  float* __restrict__ out_row = out + (static_cast<std::int64_t>(row_idx) * plane);
  const bool vec4 = (plane % 4) == 0 && (reinterpret_cast<std::uintptr_t>(row) % 16U) == 0U &&
                    (reinterpret_cast<std::uintptr_t>(out_row) % 16U) == 0U;
  const std::int64_t idx = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (vec4) {
    const std::int64_t p4 = plane / 4;
    if (idx >= p4) return;
    const float4 v = reinterpret_cast<const float4*>(row)[idx];
    const float s0 = sinf(v.x * a);
    const float s1 = sinf(v.y * a);
    const float s2 = sinf(v.z * a);
    const float s3 = sinf(v.w * a);
    reinterpret_cast<float4*>(out_row)[idx] =
        make_float4(fmaf(s0 * s0, inv_b, v.x), fmaf(s1 * s1, inv_b, v.y), fmaf(s2 * s2, inv_b, v.z),
                    fmaf(s3 * s3, inv_b, v.w));
  } else {
    if (idx >= plane) return;
    const float xv = row[idx];
    const float s = sinf(xv * a);
    out_row[idx] = fmaf(s * s, inv_b, xv);
  }
}

__global__ void WeightNormKernel(const float* __restrict__ v, const float* __restrict__ g,
                                 float* __restrict__ out, int inner) {
  constexpr int kMaxWarps = 8;  // up to 256 threads
  __shared__ float warp_sums[kMaxWarps];
  __shared__ float s_scale;
  const int o = static_cast<int>(blockIdx.x);
  const float* __restrict__ row = v + (static_cast<std::int64_t>(o) * inner);
  float* __restrict__ out_row = out + (static_cast<std::int64_t>(o) * inner);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % WARP_SIZE;
  const int warp = tid / WARP_SIZE;
  const int warps = static_cast<int>(blockDim.x) / WARP_SIZE;
  const bool vec4 = (inner % 4) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(row) % 16U) == 0U &&
                    (reinterpret_cast<std::uintptr_t>(out_row) % 16U) == 0U;
  const int i4 = inner / 4;
  float sum_sq = 0.0f;
  // Single-pass register cache for vec4 rows that fit in 1 float4 per thread
  // (avoids re-reading weights from DRAM in pass 2).
  float4 cached{};
  const bool single_vec4 = vec4 && (i4 <= static_cast<int>(blockDim.x));
  if (single_vec4) {
    if (tid < i4) {
      cached = reinterpret_cast<const float4*>(row)[tid];
      sum_sq = fmaf(cached.x, cached.x, sum_sq);
      sum_sq = fmaf(cached.y, cached.y, sum_sq);
      sum_sq = fmaf(cached.z, cached.z, sum_sq);
      sum_sq = fmaf(cached.w, cached.w, sum_sq);
    }
  } else if (vec4) {
    const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row);
    for (int i = tid; i < i4; i += static_cast<int>(blockDim.x)) {
      const float4 x = r4[i];
      sum_sq = fmaf(x.x, x.x, sum_sq);
      sum_sq = fmaf(x.y, x.y, sum_sq);
      sum_sq = fmaf(x.z, x.z, sum_sq);
      sum_sq = fmaf(x.w, x.w, sum_sq);
    }
  } else {
    for (int i = tid; i < inner; i += static_cast<int>(blockDim.x)) {
      const float x = row[i];
      sum_sq = fmaf(x, x, sum_sq);
    }
  }
  sum_sq = warp_reduce_sum(sum_sq);
  float scale = 0.0f;
  if (warps == 1) {
    if (lane == 0) scale = g[o] * rsqrtf(sum_sq);
    scale = __shfl_sync(0xffffffffU, scale, 0);
  } else {
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
      float total = lane < warps ? warp_sums[lane] : 0.0f;
      total = warp_reduce_sum(total);
      if (lane == 0) s_scale = g[o] * rsqrtf(total);
    }
    __syncthreads();
    scale = s_scale;
  }
  if (single_vec4) {
    if (tid < i4) {
      reinterpret_cast<float4*>(out_row)[tid] =
          make_float4(cached.x * scale, cached.y * scale, cached.z * scale, cached.w * scale);
    }
  } else if (vec4) {
    const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row);
    float4* __restrict__ o4 = reinterpret_cast<float4*>(out_row);
    for (int i = tid; i < i4; i += static_cast<int>(blockDim.x)) {
      const float4 x = r4[i];
      o4[i] = make_float4(x.x * scale, x.y * scale, x.z * scale, x.w * scale);
    }
  } else {
    for (int i = tid; i < inner; i += static_cast<int>(blockDim.x)) {
      out_row[i] = row[i] * scale;
    }
  }
}

}  // namespace

std::expected<void, KernelFailure> RunInstanceNormAffine(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckInstanceNormAffine(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* gb = node->src[1];
    float eps = 0.0f, gamma_bias = 0.0f;
    const std::int32_t eps_bits = LlmpOpInt(node, 0);
    const std::int32_t bias_bits = LlmpOpInt(node, 1);
    std::memcpy(&eps, &eps_bits, sizeof(eps));
    std::memcpy(&gamma_bias, &bias_bits, sizeof(gamma_bias));
    const unsigned blocks = static_cast<unsigned>(x->ne[2] * x->ne[3]);
    InstanceNormAffineKernel<<<blocks, 256U, 0, context.stream()>>>(
        static_cast<const float*>(x->data), static_cast<const float*>(gb->data),
        static_cast<float*>(node->data), static_cast<int>(x->ne[0]), static_cast<int>(x->ne[2]),
        eps, gamma_bias);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunSnakeAlpha(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSnakeAlpha(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* alpha = node->src[1];
    const std::int64_t plane = x->ne[0] * x->ne[1];
    const unsigned rows = static_cast<unsigned>(x->ne[2] * x->ne[3]);
    const bool vec4 = (plane % 4) == 0 &&
                      (reinterpret_cast<std::uintptr_t>(x->data) % 16U) == 0U &&
                      (reinterpret_cast<std::uintptr_t>(node->data) % 16U) == 0U;
    const std::int64_t items = vec4 ? (plane / 4) : plane;
    const unsigned bx = static_cast<unsigned>((items + kThreads - 1) / kThreads);
    const dim3 grid(bx, rows, 1);
    SnakeAlphaKernel<<<grid, kThreads, 0, context.stream()>>>(
        static_cast<const float*>(x->data), static_cast<const float*>(alpha->data),
        static_cast<float*>(node->data), plane, static_cast<int>(x->ne[2]));
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunSnakeBeta(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSnakeBeta(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* alpha = node->src[1];
    const ggml_tensor* beta = node->src[2];
    const std::int64_t plane = x->ne[0] * x->ne[1];
    const unsigned rows = static_cast<unsigned>(x->ne[2] * x->ne[3]);
    const bool vec4 = (plane % 4) == 0 && (reinterpret_cast<std::uintptr_t>(x->data) % 16U) == 0U &&
                      (reinterpret_cast<std::uintptr_t>(node->data) % 16U) == 0U;
    const std::int64_t items = vec4 ? (plane / 4) : plane;
    const unsigned bx = static_cast<unsigned>((items + kThreads - 1) / kThreads);
    const dim3 grid(bx, rows, 1);
    SnakeBetaKernel<<<grid, kThreads, 0, context.stream()>>>(
        static_cast<const float*>(x->data), static_cast<const float*>(alpha->data),
        static_cast<const float*>(beta->data), static_cast<float*>(node->data), plane,
        static_cast<int>(x->ne[2]));
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunWeightNorm(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckWeightNorm(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* v = node->src[0];
    const ggml_tensor* g = node->src[1];
    const int inner = static_cast<int>(v->ne[0]);
    const int work = (inner % 4) == 0 ? (inner / 4) : inner;
    const unsigned threads = work <= 32 ? 32U : (work <= 64 ? 64U : (work <= 128 ? 128U : 256U));
    const unsigned blocks = static_cast<unsigned>(v->ne[1]);
    WeightNormKernel<<<blocks, threads, 0, context.stream()>>>(
        static_cast<const float*>(v->data), static_cast<const float*>(g->data),
        static_cast<float*>(node->data), inner);
    CUDA_CHECK(cudaGetLastError());
  });
}

}  // namespace llmp::kernels::ggml
