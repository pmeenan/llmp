// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Fused MLA latent KV cache preparation (llmp.mla.kv_prep):
// Computes RMSNorm(kva[0:kv_lora_rank]) * kv_a_norm and optional RoPE(kva[kv_lora_rank:kd])
// and writes F16 cells directly into 1..4 owners' latent KV caches in a single launch.
// Built without -use_fast_math so YaRN RoPE cosf/sinf retain full precision at long positions.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>

#include "base/bytes.h"
#include "common.cuh"
#include "convert.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kMlaKvPrepThreads = 128;

struct MlaKvPrepOwner {
  char* cache;
  const void* store_ids;
  std::size_t cache_row_bytes;
  std::int64_t row_end;
  bool ids_i32;
};

struct MlaKvPrepArgs {
  const char* kva;
  const float* norm;
  const std::int32_t* pos;
  std::size_t kva_row_bytes;
  int kv_lora_rank;
  int qk_rope_dim;
  int owners_count;
  float eps;
  float rope_base;
  float freq_scale;
  float ext_factor;
  float attn_factor;
  float corr_lo;
  float corr_hi;
  bool neox;
  bool nope;
  MlaKvPrepOwner owners[kMlaKvPrepOwnersMax];
};

static_assert(sizeof(MlaKvPrepArgs) <= 4096);

__device__ __forceinline__ float WarpSumF32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__global__ void __launch_bounds__(kMlaKvPrepThreads)
    MlaKvPrepKernel(const __grid_constant__ MlaKvPrepArgs args) {
  ggml_cuda_pdl_sync();

  const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  // Locate this row's owner (at most 4 owners, pure register/constant-memory scan).
  int owner_idx = 0;
  std::int64_t prev_end = 0;
#pragma unroll
  for (int o = 0; o < kMlaKvPrepOwnersMax; ++o) {
    if (o < args.owners_count) {
      if (row < args.owners[o].row_end) {
        owner_idx = o;
        break;
      }
      prev_end = args.owners[o].row_end;
    }
  }
  const MlaKvPrepOwner& own = args.owners[owner_idx];
  const std::int64_t local_row = row - prev_end;
  const std::int64_t cell =
      own.ids_i32 ? static_cast<std::int64_t>(static_cast<const std::int32_t*>(own.store_ids)[local_row])
                  : static_cast<const std::int64_t*>(own.store_ids)[local_row];

  const auto* kva_row =
      reinterpret_cast<const float*>(args.kva + static_cast<std::size_t>(row) * args.kva_row_bytes);
  auto* dst_row =
      reinterpret_cast<half*>(own.cache + static_cast<std::size_t>(cell) * own.cache_row_bytes);

  const int kv_lora = args.kv_lora_rank;
  const bool vec4_ok =
      (kv_lora % 4 == 0) && ((reinterpret_cast<std::uintptr_t>(kva_row) & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(args.norm) & 15U) == 0U);

  __shared__ float warp_sum[4];
  float sum = 0.0f;
  float4 cached = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const int n4 = kv_lora >> 2;
  const bool single_pass = vec4_ok && (n4 <= kMlaKvPrepThreads);

  if (single_pass) {
    if (tid < n4) {
      cached = reinterpret_cast<const float4*>(kva_row)[tid];
      sum = cached.x * cached.x + cached.y * cached.y + cached.z * cached.z + cached.w * cached.w;
    }
  } else if (vec4_ok) {
    const auto* x4 = reinterpret_cast<const float4*>(kva_row);
    for (int i = tid; i < n4; i += kMlaKvPrepThreads) {
      const float4 v = x4[i];
      sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  } else {
    for (int c = tid; c < kv_lora; c += kMlaKvPrepThreads) {
      const float v = kva_row[c];
      sum += v * v;
    }
  }

  sum = WarpSumF32(sum);
  if (lane == 0) warp_sum[warp] = sum;
  __syncthreads();
  const float total = warp_sum[0] + warp_sum[1] + warp_sum[2] + warp_sum[3];
  const float inv_rms = rsqrtf((total / static_cast<float>(kv_lora)) + args.eps);

  // Write RMSNorm(c_kv) * kv_a_norm directly to F16 cache.
  const bool dst_vec4_ok =
      vec4_ok && ((reinterpret_cast<std::uintptr_t>(dst_row) & 7U) == 0U);
  if (single_pass && dst_vec4_ok) {
    if (tid < n4) {
      const float4 wv = reinterpret_cast<const float4*>(args.norm)[tid];
      const half2 h01 = __floats2half2_rn(cached.x * inv_rms * wv.x, cached.y * inv_rms * wv.y);
      const half2 h23 = __floats2half2_rn(cached.z * inv_rms * wv.z, cached.w * inv_rms * wv.w);
      auto* dst_h2 = reinterpret_cast<half2*>(dst_row);
      dst_h2[2 * tid] = h01;
      dst_h2[2 * tid + 1] = h23;
    }
  } else if (vec4_ok && dst_vec4_ok) {
    const auto* x4 = reinterpret_cast<const float4*>(kva_row);
    const auto* w4 = reinterpret_cast<const float4*>(args.norm);
    auto* dst_h2 = reinterpret_cast<half2*>(dst_row);
    for (int i = tid; i < n4; i += kMlaKvPrepThreads) {
      const float4 xv = x4[i];
      const float4 wv = w4[i];
      dst_h2[2 * i] = __floats2half2_rn(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y);
      dst_h2[2 * i + 1] = __floats2half2_rn(xv.z * inv_rms * wv.z, xv.w * inv_rms * wv.w);
    }
  } else {
    for (int c = tid; c < kv_lora; c += kMlaKvPrepThreads) {
      dst_row[c] = ggml_cuda_cast<half>(kva_row[c] * inv_rms * args.norm[c]);
    }
  }

  // Optional decoupled RoPE key written directly to dst_row[kv_lora .. kv_lora + qk_rope_dim).
  const int rope_dim = args.qk_rope_dim;
  if (rope_dim > 0) {
    const float* k_r = kva_row + kv_lora;
    half* dst_r = dst_row + kv_lora;
    if (args.nope) {
      for (int c = tid; c < rope_dim; c += kMlaKvPrepThreads) {
        dst_r[c] = ggml_cuda_cast<half>(k_r[c]);
      }
    } else {
      const int pairs = rope_dim >> 1;
      const float pos = static_cast<float>(args.pos[row]);
      for (int pr = tid; pr < pairs; pr += kMlaKvPrepThreads) {
        const int idx0 = args.neox ? pr : (2 * pr);
        const int idx1 = args.neox ? (pr + pairs) : (2 * pr + 1);
        const float freq =
            1.0f / powf(args.rope_base, (2.0f * static_cast<float>(pr)) / static_cast<float>(rope_dim));
        const float theta_extrap = pos * freq;
        const float theta_interp = args.freq_scale * theta_extrap;
        float theta = theta_interp;
        float magnitude = args.attn_factor;
        if (args.ext_factor != 0.0f) {
          const float y = (static_cast<float>(pr) - args.corr_lo) /
                          fmaxf(0.001f, args.corr_hi - args.corr_lo);
          const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * args.ext_factor;
          theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
          magnitude *= 1.0f + 0.1f * logf(1.0f / args.freq_scale);
        }
        const float c_val = cosf(theta) * magnitude;
        const float s_val = sinf(theta) * magnitude;
        const float x0 = k_r[idx0];
        const float x1 = k_r[idx1];
        dst_r[idx0] = ggml_cuda_cast<half>(x0 * c_val - x1 * s_val);
        dst_r[idx1] = ggml_cuda_cast<half>(x0 * s_val + x1 * c_val);
      }
    }
  }

  ggml_cuda_pdl_lc();
}

}  // namespace

std::expected<void, KernelFailure> RunMlaKvPrep(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMlaKvPrep(node); !checked) {
    return checked;
  }
  const std::int32_t flags = LlmpOpInt(node, 7);
  const int owners = (flags >> 8) & 0xFF;
  const ggml_tensor* kva = node->src[0];
  const ggml_tensor* norm = node->src[1];
  const ggml_tensor* pos = node->src[2];
  const ggml_tensor* cache0 = node->src[3];

  MlaKvPrepArgs args{};
  args.kva = static_cast<const char*>(kva->data);
  args.norm = static_cast<const float*>(norm->data);
  args.pos = static_cast<const std::int32_t*>(pos->data);
  args.kva_row_bytes = kva->nb[1];
  args.kv_lora_rank = static_cast<int>(norm->ne[0]);
  args.qk_rope_dim = static_cast<int>(cache0->ne[0] - norm->ne[0]);
  args.owners_count = owners;
  args.eps = LlmpOpFloat(node, 0);
  args.rope_base = LlmpOpFloat(node, 1);
  args.freq_scale = LlmpOpFloat(node, 2);
  args.ext_factor = LlmpOpFloat(node, 3);
  args.attn_factor = LlmpOpFloat(node, 4);
  args.corr_lo = LlmpOpFloat(node, 5);
  args.corr_hi = LlmpOpFloat(node, 6);
  args.neox = (flags & 1) != 0;
  args.nope = (flags & 2) != 0;

  std::int64_t row_end = 0;
  for (int o = 0; o < owners; ++o) {
    const ggml_tensor* cache = node->src[3 + (2 * o)];
    const ggml_tensor* ids = node->src[4 + (2 * o)];
    row_end += ids->ne[0];
    args.owners[o] = MlaKvPrepOwner{
        .cache = static_cast<char*>(cache->data),
        .store_ids = ids->data,
        .cache_row_bytes = cache->nb[1],
        .row_end = row_end,
        .ids_i32 = ids->type == GGML_TYPE_I32,
    };
  }

  const unsigned blocks = static_cast<unsigned>(kva->ne[1]);
  return launch.Run(base::Bytes(0), [args, blocks](ggml_backend_cuda_context& context) {
    const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(kMlaKvPrepThreads), 0,
                                            context.stream());
    ggml_cuda_kernel_launch(MlaKvPrepKernel, lp, args);
  });
}

}  // namespace llmp::kernels::ggml
