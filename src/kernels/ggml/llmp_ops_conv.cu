// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// L2Clip, Llama4QueryScale, DynamicConv, ShortConv, GatedShortConv, and
// ShortConvKvPrep kernels and launchers (split from llmp_ops.cu).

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

}  // namespace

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

__global__ void Llama4QueryScaleKernel(const float* __restrict__ q,
                                       const std::int32_t* __restrict__ pos,
                                       float* __restrict__ out, std::int64_t row_elems,
                                       std::int64_t rows, float beta, std::int32_t orig_ctx) {
  const std::int64_t r = static_cast<std::int64_t>(blockIdx.x);
  if (r >= rows) return;
  __shared__ float s_scale;
  if (threadIdx.x == 0) {
    const std::int32_t p = pos[r];
    s_scale =
        (beta > 0.0f && orig_ctx > 0 && p >= orig_ctx)
            ? static_cast<float>(
                  1.0 + (static_cast<double>(beta) *
                         log1p(floor(static_cast<double>(p) / static_cast<double>(orig_ctx)))))
            : 1.0f;
  }
  __syncthreads();
  const float scale = s_scale;
  const std::int64_t base = r * row_elems;
  for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x); i < row_elems;
       i += static_cast<std::int64_t>(blockDim.x)) {
    out[base + i] = q[base + i] * scale;
  }
}

}  // namespace

std::expected<void, KernelFailure> RunLlama4QueryScale(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckLlama4QueryScale(node); !checked) return checked;
  const std::int64_t check_rows = node->src[0]->ne[2];
  if (check_rows <= 0 || check_rows > 2147483647LL) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kRejected,
                      .detail = "llama4_query_scale rows must be in [1, INT32_MAX]"});
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* pos = node->src[1];
    const std::int64_t row_elems = q->ne[0] * q->ne[1];
    const std::int64_t rows = q->ne[2];
    const float beta = LlmpOpFloat(node, 0);
    const std::int32_t orig_ctx = LlmpOpInt(node, 1);
    const unsigned threads = row_elems <= 128 ? 128U : 256U;
    const dim3 grid(static_cast<unsigned>(rows));
    const auto params = ggml_cuda_kernel_launch_params(grid, dim3(threads), 0, context.stream());
    ggml_cuda_kernel_launch(Llama4QueryScaleKernel, params, static_cast<const float*>(q->data),
                            static_cast<const std::int32_t*>(pos->data),
                            static_cast<float*>(node->data), row_elems, rows, beta, orig_ctx);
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

}  // namespace llmp::kernels::ggml
