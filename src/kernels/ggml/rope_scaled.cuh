// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The scaled rotations GGML's rope kernels do not compute: Llama 3's
// frequency smoothing (GGML_OP_ROPE with ext_factor < 0 and an original
// context), proportional rotation of the first `rotated_dims` of the
// rotated dimensions (op_params[11]) and YaRN over an unrounded correction
// range (op_params[12] = 1; upstream's rope_yarn_corr_dims floors and
// ceils it), into F32 rows or, through row ids, F16 cache rows: one kernel
// for ops.cu's rope and rope-store and ops_ext.cu's rope_ext.
//
// Everything here has internal linkage on purpose: its includers compile
// with different math flags (ops_ext.cu with -use_fast_math, ops.cu
// without; CMakeLists.txt), and each keeps its own arithmetic.

#ifndef LLMP_KERNELS_GGML_ROPE_SCALED_CUH_
#define LLMP_KERNELS_GGML_ROPE_SCALED_CUH_

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "ggml.h"

namespace llmp::kernels::ggml {
namespace {  // NOLINT(cert-dcl59-cpp,google-build-namespaces): see above

template <typename T>
__device__ T ScaledRopeOut(float v);
template <>
__device__ float ScaledRopeOut<float>(float v) {
  return v;
}
template <>
__device__ half ScaledRopeOut<half>(float v) {
  return __float2half(v);
}

// One block a row; dimensions outside the rotation (before n_offs, past
// n_dims, or past the proportional `rotated_dims`) copied. With kSetRows,
// row i1 of token i2 goes to cache row row_ids[i2] (its heads packed).
template <typename DstT, bool kSetRows>
__global__ void ScaledRopeKernel(const char* x_bytes, const std::int32_t* pos_data,
                                 const float* freq_factors, const std::int64_t* row_ids,
                                 char* dst_bytes, std::int64_t ne0, std::int64_t ne1,
                                 std::int64_t ne2, std::size_t x_nb1, std::size_t x_nb2,
                                 std::size_t x_nb3, std::size_t dst_nb1, std::size_t dst_nb2,
                                 std::size_t dst_nb3, int n_dims, int n_offs, int n_ctx_orig,
                                 float freq_base, float freq_scale, float attn_factor,
                                 float beta_fast, float beta_slow, bool neox, bool inverse,
                                 bool llama3, int rotated_dims, float ext_factor, float corr_lo,
                                 float corr_hi, float llama4_beta = 0.0f,
                                 int llama4_orig_ctx = 0) {
  const std::int64_t flat = blockIdx.x;
  const std::int64_t i1 = flat % ne1;
  const std::int64_t rem = flat / ne1;
  const std::int64_t i2 = rem % ne2;
  const std::int64_t i3 = rem / ne2;
  const auto* x_row = reinterpret_cast<const float*>(
      x_bytes + static_cast<std::size_t>(i1) * x_nb1 + static_cast<std::size_t>(i2) * x_nb2 +
      static_cast<std::size_t>(i3) * x_nb3);
  DstT* dst_row = nullptr;
  if constexpr (kSetRows) {
    dst_row = reinterpret_cast<DstT*>(dst_bytes + static_cast<std::size_t>(row_ids[i2]) * dst_nb1) +
              i1 * ne0;
  } else {
    dst_row = reinterpret_cast<DstT*>(dst_bytes + static_cast<std::size_t>(i1) * dst_nb1 +
                                      static_cast<std::size_t>(i2) * dst_nb2 +
                                      static_cast<std::size_t>(i3) * dst_nb3);
  }
  const int pairs = n_dims / 2;
  const int active_pairs = rotated_dims >= 0 ? rotated_dims / 2 : pairs;
  const std::int32_t pos_i = pos_data[i2];
  const float qscale =
      (llama4_beta > 0.0f && llama4_orig_ctx > 0 && pos_i >= llama4_orig_ctx)
          ? static_cast<float>(
                1.0 + (static_cast<double>(llama4_beta) *
                       log1p(floor(static_cast<double>(pos_i) /
                                   static_cast<double>(llama4_orig_ctx)))))
          : 1.0f;
  for (int c = static_cast<int>(threadIdx.x); c < static_cast<int>(ne0);
       c += static_cast<int>(blockDim.x)) {
    const int relative = c - n_offs;
    if (relative < 0 || relative >= n_dims ||
        (neox ? relative % pairs : relative / 2) >= active_pairs) {
      dst_row[c] = ScaledRopeOut<DstT>(x_row[c] * qscale);
    }
  }
  const float pos = static_cast<float>(pos_i);
  const float old_ctx = static_cast<float>(n_ctx_orig);
  const float low_freq_wavelen = old_ctx / beta_slow;
  const float high_freq_wavelen = old_ctx / beta_fast;
  const float mscale = llama3 && attn_factor == 0.0f ? 1.0f : attn_factor;
  for (int pr = static_cast<int>(threadIdx.x); pr < active_pairs;
       pr += static_cast<int>(blockDim.x)) {
    const int idx0 = neox ? (n_offs + pr) : (n_offs + 2 * pr);
    const int idx1 = neox ? (idx0 + pairs) : (idx0 + 1);
    const float base_theta =
        powf(freq_base, (2.0f * static_cast<float>(pr)) / static_cast<float>(n_dims));
    const float freq = 1.0f / base_theta;
    const float wavelen = 6.28318530717958647692f / freq;
    float scaled_freq = llama3 ? freq : freq * freq_scale;
    if (llama3 && wavelen > low_freq_wavelen) {
      scaled_freq = freq * freq_scale;
    } else if (llama3 && wavelen > high_freq_wavelen && beta_fast > beta_slow) {
      const float smooth = (old_ctx / wavelen - beta_slow) / (beta_fast - beta_slow);
      scaled_freq = (1.0f - smooth) * freq * freq_scale + smooth * freq;
    }
    const float ff = freq_factors != nullptr ? freq_factors[pr] : 1.0f;
    float theta = (pos * scaled_freq) / ff;
    float magnitude = mscale;
    if (!llama3 && ext_factor > 0.0f) {
      // YaRN (rope.cu's rope_yarn) over the host's correction range. Only
      // ops.cu's copy (compiled without -use_fast_math) runs it: queries
      // and the rope-store's keys must rotate a position alike, and
      // __sinf/__cosf lose the angle at long positions (ops.h
      // LaunchUnroundedYarnRope).
      const float theta_extrap = (pos * freq) / ff;
      const float theta_interp = freq_scale * theta_extrap;
      const float y = (static_cast<float>(pr) - corr_lo) / fmaxf(0.001f, corr_hi - corr_lo);
      const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * ext_factor;
      theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
      magnitude *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    const float c_val = cosf(theta) * magnitude;
    const float s_val = (inverse ? -sinf(theta) : sinf(theta)) * magnitude;
    const float x0 = x_row[idx0];
    const float x1 = x_row[idx1];
    dst_row[idx0] = ScaledRopeOut<DstT>((x0 * c_val - x1 * s_val) * qscale);
    dst_row[idx1] = ScaledRopeOut<DstT>((x0 * s_val + x1 * c_val) * qscale);
  }
}

// Fused RMS-norm * weight + scaled RoPE (one block a row, 128 threads, dynamic
// shared memory ne0 * sizeof(float) holding the normalized row).
template <typename Out = float>
__global__ void __launch_bounds__(128)
    ScaledNormRopeKernel(const char* x_bytes, const float* __restrict__ weight, float eps,
                         const std::int32_t* pos_data, const float* freq_factors, char* dst_bytes,
                         std::int64_t ne0, std::int64_t ne1, std::int64_t ne2, std::size_t x_nb1,
                         std::size_t x_nb2, std::size_t x_nb3, std::size_t dst_nb1,
                         std::size_t dst_nb2, std::size_t dst_nb3, int n_dims, int n_offs,
                         int n_ctx_orig, float freq_base, float freq_scale, float attn_factor,
                         float beta_fast, float beta_slow, bool neox, bool llama3, int rotated_dims,
                         float ext_factor, float corr_lo, float corr_hi) {
  extern __shared__ float s_row[];
  __shared__ float warp_sum[4];
  const std::int64_t flat = blockIdx.x;
  const std::int64_t i1 = flat % ne1;
  const std::int64_t rem = flat / ne1;
  const std::int64_t i2 = rem % ne2;
  const std::int64_t i3 = rem / ne2;
  const auto* x4 = reinterpret_cast<const float4*>(x_bytes + static_cast<std::size_t>(i1) * x_nb1 +
                                                   static_cast<std::size_t>(i2) * x_nb2 +
                                                   static_cast<std::size_t>(i3) * x_nb3);
  const auto* w4 = reinterpret_cast<const float4*>(weight);
  auto* s4 = reinterpret_cast<float4*>(s_row);
  auto* dst_row = reinterpret_cast<Out*>(dst_bytes + static_cast<std::size_t>(i1) * dst_nb1 +
                                         static_cast<std::size_t>(i2) * dst_nb2 +
                                         static_cast<std::size_t>(i3) * dst_nb3);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n4 = static_cast<int>(ne0 >> 2);

  float sum = 0.0f;
  float4 cached_x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const bool single_pass = (n4 <= 128);
  if (single_pass) {
    if (tid < n4) {
      cached_x = x4[tid];
      sum = cached_x.x * cached_x.x + cached_x.y * cached_x.y + cached_x.z * cached_x.z +
            cached_x.w * cached_x.w;
    }
  } else {
    for (int i = tid; i < n4; i += 128) {
      const float4 v = x4[i];
      sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
  if (lane == 0) warp_sum[warp] = sum;
  __syncthreads();
  const float total = warp_sum[0] + warp_sum[1] + warp_sum[2] + warp_sum[3];
  const float norm_scale = rsqrtf((total / static_cast<float>(ne0)) + eps);
  for (int i = tid; i < n4; i += 128) {
    const float4 xv = single_pass ? cached_x : x4[i];
    const float4 wv = w4[i];
    s4[i] = make_float4(norm_scale * xv.x * wv.x, norm_scale * xv.y * wv.y,
                        norm_scale * xv.z * wv.z, norm_scale * xv.w * wv.w);
  }
  __syncthreads();

  const int pairs = n_dims / 2;
  const int active_pairs = rotated_dims >= 0 ? rotated_dims / 2 : pairs;
  if constexpr (std::is_same_v<Out, float>) {
    const bool dst_vec4 = (reinterpret_cast<std::uintptr_t>(dst_row) & 15U) == 0U;
    if (dst_vec4 && (n_offs & 3) == 0 && (n_dims & 3) == 0 && active_pairs == pairs) {
      auto* dst4 = reinterpret_cast<float4*>(dst_row);
      for (int i = tid; i < n4; i += 128) {
        const int c = i << 2;
        if (c < n_offs || c >= n_offs + n_dims) {
          dst4[i] = s4[i];
        }
      }
    } else {
      for (int c = tid; c < static_cast<int>(ne0); c += 128) {
        const int relative = c - n_offs;
        if (relative < 0 || relative >= n_dims ||
            (neox ? relative % pairs : relative / 2) >= active_pairs) {
          dst_row[c] = s_row[c];
        }
      }
    }
  } else {
    for (int c = tid; c < static_cast<int>(ne0); c += 128) {
      const int relative = c - n_offs;
      if (relative < 0 || relative >= n_dims ||
          (neox ? relative % pairs : relative / 2) >= active_pairs) {
        dst_row[c] = __float2half_rn(s_row[c]);
      }
    }
  }
  const float pos = static_cast<float>(pos_data[i2]);
  const float old_ctx = static_cast<float>(n_ctx_orig);
  const float low_freq_wavelen = old_ctx / beta_slow;
  const float high_freq_wavelen = old_ctx / beta_fast;
  const float mscale = llama3 && attn_factor == 0.0f ? 1.0f : attn_factor;
  for (int pr = tid; pr < active_pairs; pr += 128) {
    const int idx0 = neox ? (n_offs + pr) : (n_offs + 2 * pr);
    const int idx1 = neox ? (idx0 + pairs) : (idx0 + 1);
    const float base_theta =
        powf(freq_base, (2.0f * static_cast<float>(pr)) / static_cast<float>(n_dims));
    const float freq = 1.0f / base_theta;
    const float wavelen = 6.28318530717958647692f / freq;
    float scaled_freq = llama3 ? freq : freq * freq_scale;
    if (llama3 && wavelen > low_freq_wavelen) {
      scaled_freq = freq * freq_scale;
    } else if (llama3 && wavelen > high_freq_wavelen && beta_fast > beta_slow) {
      const float smooth = (old_ctx / wavelen - beta_slow) / (beta_fast - beta_slow);
      scaled_freq = (1.0f - smooth) * freq * freq_scale + smooth * freq;
    }
    const float ff = freq_factors != nullptr ? freq_factors[pr] : 1.0f;
    float theta = (pos * scaled_freq) / ff;
    float magnitude = mscale;
    if (!llama3 && ext_factor > 0.0f) {
      const float theta_extrap = (pos * freq) / ff;
      const float theta_interp = freq_scale * theta_extrap;
      const float y = (static_cast<float>(pr) - corr_lo) / fmaxf(0.001f, corr_hi - corr_lo);
      const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * ext_factor;
      theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
      magnitude *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    const float c_val = cosf(theta) * magnitude;
    const float s_val = sinf(theta) * magnitude;
    const float x0 = s_row[idx0];
    const float x1 = s_row[idx1];
    const float y0 = x0 * c_val - x1 * s_val;
    const float y1 = x0 * s_val + x1 * c_val;
    if constexpr (std::is_same_v<Out, float>) {
      dst_row[idx0] = y0;
      dst_row[idx1] = y1;
    } else {
      dst_row[idx0] = __float2half_rn(y0);
      dst_row[idx1] = __float2half_rn(y1);
    }
  }
}

// Llama 3's smoothing, as GGML's rope parameters carry it.
bool IsLlama3Rope(const ggml_tensor* rope) {
  float ext_factor = 0.0f;
  std::memcpy(&ext_factor, rope->op_params + 7, sizeof(float));
  return ext_factor < 0.0f && rope->op_params[4] > 0;
}

// YaRN over the unrounded correction range (lower.cc's word 12).
bool IsUnroundedYarnRope(const ggml_tensor* rope) {
  float ext_factor = 0.0f;
  std::memcpy(&ext_factor, rope->op_params + 7, sizeof(float));
  return rope->op_params[12] != 0 && ext_factor > 0.0f;
}

// Llama4 / Ministral3 query scaling fused into RoPE (lower.cc words 13 and 14).
bool IsLlama4QueryScaleRope(const ggml_tensor* rope) {
  float beta = 0.0f;
  std::memcpy(&beta, rope->op_params + 13, sizeof(float));
  return beta > 0.0f && rope->op_params[14] > 0;
}

// The rotations only this launcher computes.
bool IsScaledRope(const ggml_tensor* rope) {
  return IsLlama3Rope(rope) || rope->op_params[11] != 0 || rope->op_params[12] != 0 ||
         IsLlama4QueryScaleRope(rope);
}

// `rope`'s rotation of its source into `rope` itself (set_rows null) or
// into set_rows's F16 cache rows at its row ids. When DstT is half and
// set_rows is null, writes packed F16 rows directly (rope->nb divided by 2).
template <typename DstT = float>
void LaunchScaledRope(cudaStream_t stream, const ggml_tensor* rope, ggml_tensor* set_rows) {
  const ggml_tensor* x = rope->src[0];
  const auto* pos = static_cast<const std::int32_t*>(rope->src[1]->data);
  const auto* ff =
      rope->src[2] != nullptr ? static_cast<const float*>(rope->src[2]->data) : nullptr;
  const int n_dims = rope->op_params[1];
  const int mode = rope->op_params[2];
  const int n_offs = rope->op_params[15];
  const int n_ctx_orig = rope->op_params[4];
  const int rotated_dims = rope->op_params[11] != 0 ? rope->op_params[11] - 1 : -1;
  float freq_base = 0.0f, freq_scale = 0.0f, attn_factor = 0.0f, beta_fast = 0.0f, beta_slow = 0.0f;
  std::memcpy(&freq_base, rope->op_params + 5, sizeof(float));
  std::memcpy(&freq_scale, rope->op_params + 6, sizeof(float));
  std::memcpy(&attn_factor, rope->op_params + 8, sizeof(float));
  std::memcpy(&beta_fast, rope->op_params + 9, sizeof(float));
  std::memcpy(&beta_slow, rope->op_params + 10, sizeof(float));
  float llama4_beta = 0.0f;
  std::memcpy(&llama4_beta, rope->op_params + 13, sizeof(float));
  const int llama4_orig_ctx = rope->op_params[14];
  const bool neox = (mode & GGML_ROPE_TYPE_NEOX) != 0;
  const bool inverse = rope->op == GGML_OP_ROPE_BACK;
  const bool llama3 = IsLlama3Rope(rope);
  float ext_factor = 0.0f;
  std::memcpy(&ext_factor, rope->op_params + 7, sizeof(float));
  // ggml's correction range (ggml.c ggml_rope_yarn_corr_dims), or the same
  // two values before its floor and ceil.
  std::array<float, 2> corr{};
  if (!llama3 && ext_factor > 0.0f) {
    if (IsUnroundedYarnRope(rope)) {
      const auto dim = [&](float rotations) {
        return static_cast<float>(n_dims) *
               logf(static_cast<float>(n_ctx_orig) / (rotations * 2.0f * 3.14159265358979323846f)) /
               (2.0f * logf(freq_base));
      };
      corr[0] = fmaxf(0.0f, dim(beta_fast));
      corr[1] = fminf(static_cast<float>(n_dims - 1), dim(beta_slow));
    } else {
      ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow,
                               /*truncate=*/true, corr.data());
    }
  } else {
    ext_factor = 0.0f;
  }
  const auto blocks = static_cast<unsigned>(x->ne[1] * x->ne[2] * x->ne[3]);
  if (blocks == 0) return;
  if (set_rows != nullptr) {
    const auto* ids = static_cast<const std::int64_t*>(set_rows->src[1]->data);
    ScaledRopeKernel<half, true><<<blocks, 128, 0, stream>>>(
        static_cast<const char*>(x->data), pos, ff, ids, static_cast<char*>(set_rows->data),
        x->ne[0], x->ne[1], x->ne[2], x->nb[1], x->nb[2], x->nb[3], set_rows->nb[1], 0, 0, n_dims,
        n_offs, n_ctx_orig, freq_base, freq_scale, attn_factor, beta_fast, beta_slow, neox, inverse,
        llama3, rotated_dims, ext_factor, corr[0], corr[1], llama4_beta, llama4_orig_ctx);
  } else {
    constexpr std::size_t kDiv = std::is_same_v<DstT, half> ? 2U : 1U;
    ScaledRopeKernel<DstT, false><<<blocks, 128, 0, stream>>>(
        static_cast<const char*>(x->data), pos, ff, nullptr, static_cast<char*>(rope->data),
        x->ne[0], x->ne[1], x->ne[2], x->nb[1], x->nb[2], x->nb[3], rope->nb[1] / kDiv,
        rope->nb[2] / kDiv, rope->nb[3] / kDiv, n_dims, n_offs, n_ctx_orig, freq_base, freq_scale,
        attn_factor, beta_fast, beta_slow, neox, inverse, llama3, rotated_dims, ext_factor, corr[0],
        corr[1], llama4_beta, llama4_orig_ctx);
  }
}

template <typename Out = float>
void LaunchScaledNormRope(cudaStream_t stream, const ggml_tensor* norm, const ggml_tensor* mul,
                          ggml_tensor* rope) {
  const ggml_tensor* x = norm->src[0];
  const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
  float eps = 0.0f;
  std::memcpy(&eps, norm->op_params, sizeof(float));
  const auto* pos = static_cast<const std::int32_t*>(rope->src[1]->data);
  const auto* ff =
      rope->src[2] != nullptr ? static_cast<const float*>(rope->src[2]->data) : nullptr;
  const int n_dims = rope->op_params[1];
  const int mode = rope->op_params[2];
  const int n_offs = rope->op_params[15];
  const int n_ctx_orig = rope->op_params[4];
  const int rotated_dims = rope->op_params[11] != 0 ? rope->op_params[11] - 1 : -1;
  float freq_base = 0.0f, freq_scale = 0.0f, attn_factor = 0.0f, beta_fast = 0.0f, beta_slow = 0.0f;
  std::memcpy(&freq_base, rope->op_params + 5, sizeof(float));
  std::memcpy(&freq_scale, rope->op_params + 6, sizeof(float));
  std::memcpy(&attn_factor, rope->op_params + 8, sizeof(float));
  std::memcpy(&beta_fast, rope->op_params + 9, sizeof(float));
  std::memcpy(&beta_slow, rope->op_params + 10, sizeof(float));
  const bool neox = (mode & GGML_ROPE_TYPE_NEOX) != 0;
  const bool llama3 = IsLlama3Rope(rope);
  float ext_factor = 0.0f;
  std::memcpy(&ext_factor, rope->op_params + 7, sizeof(float));
  std::array<float, 2> corr{};
  if (!llama3 && ext_factor > 0.0f) {
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow,
                             /*truncate=*/true, corr.data());
  } else {
    ext_factor = 0.0f;
  }
  const auto blocks = static_cast<unsigned>(x->ne[1] * x->ne[2] * x->ne[3]);
  if (blocks == 0) return;
  const std::size_t shared = static_cast<std::size_t>(x->ne[0]) * sizeof(float);
  constexpr std::size_t kDiv = std::is_same_v<Out, half> ? 2U : 1U;
  ScaledNormRopeKernel<Out><<<blocks, 128, shared, stream>>>(
      static_cast<const char*>(x->data), static_cast<const float*>(w->data), eps, pos, ff,
      static_cast<char*>(rope->data), x->ne[0], x->ne[1], x->ne[2], x->nb[1], x->nb[2], x->nb[3],
      rope->nb[1] / kDiv, rope->nb[2] / kDiv, rope->nb[3] / kDiv, n_dims, n_offs, n_ctx_orig,
      freq_base, freq_scale, attn_factor, beta_fast, beta_slow, neox, llama3, rotated_dims,
      ext_factor, corr[0], corr[1]);
}

}  // namespace
}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_ROPE_SCALED_CUH_
