// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Opt-in FP8 (OCP E4M3, D-108 / W6) KV cache CUDA kernels:
//   SetRowsFp8       F32 -> E4M3 scattered row store (zero scratch)
//   KvDecodeFp8F16   contiguous E4M3 -> F16 decode for multi-row FA2 prefill
//   FlashAttnVecFp8  direct E4M3 KV decode attention with split-K parallelism

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/kv_fp8.h"
#include "kernels/ggml/launch.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kStoreThreads = 256;
constexpr int kDecodeThreads = 256;
constexpr int kAttnWarps = 4;
constexpr int kAttnThreads = kAttnWarps * 32;
constexpr std::uint32_t kMaxFp8Splits = 32;
constexpr std::uint32_t kMinCellsPerSplit = 128;

__device__ __forceinline__ float2 Fp8x2ToFloat2(std::uint16_t raw) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

__device__ __forceinline__ std::uint8_t FloatToFp8(float v) {
  return static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ std::uint16_t Float2ToFp8x2(float2 v) {
  return static_cast<std::uint16_t>(__nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3));
}

// ------------------------------------------------------------------ SetRowsFp8

struct SetRowsFp8Params {
  const float* values;
  const void* ids;
  std::uint8_t* dst;
  std::uint64_t val_nb1;  // elements
  std::uint64_t val_nb2;
  std::uint64_t val_nb3;
  std::uint64_t ids_nb0;  // elements
  std::uint64_t ids_nb1;
  std::uint64_t ids_nb2;
  std::uint64_t dst_nb1;  // bytes
  std::uint64_t dst_nb2;
  std::uint64_t dst_nb3;
  std::uint32_t ne0;
  std::uint32_t rows;
  std::uint32_t planes;
  std::uint32_t ids_planes;
  std::uint32_t ids_batches;
  std::uint32_t total;
  bool ids64;
};

__global__ void SetRowsFp8Kernel(const __grid_constant__ SetRowsFp8Params p) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= p.total) return;

  const std::uint32_t col = idx % p.ne0;
  const std::uint32_t rem0 = idx / p.ne0;
  const std::uint32_t row = rem0 % p.rows;
  const std::uint32_t rem1 = rem0 / p.rows;
  const std::uint32_t plane = rem1 % p.planes;
  const std::uint32_t batch = rem1 / p.planes;

  const std::uint32_t ids_plane = plane % p.ids_planes;
  const std::uint32_t ids_batch = batch % p.ids_batches;
  const std::uint64_t id_off = row * p.ids_nb0 + ids_plane * p.ids_nb1 + ids_batch * p.ids_nb2;
  const std::int64_t dst_row = p.ids64 ? static_cast<const std::int64_t*>(p.ids)[id_off]
                                       : static_cast<const std::int32_t*>(p.ids)[id_off];

  const float val = p.values[row * p.val_nb1 + plane * p.val_nb2 + batch * p.val_nb3 + col];
  p.dst[dst_row * p.dst_nb1 + plane * p.dst_nb2 + batch * p.dst_nb3 + col] = FloatToFp8(val);
}

__global__ void SetRowsFp8Vec2Kernel(const __grid_constant__ SetRowsFp8Params p) {
  const std::uint32_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t pairs_per_row = p.ne0 >> 1;
  const std::uint32_t total_pairs = p.total >> 1;
  if (pair_idx >= total_pairs) return;

  const std::uint32_t col2 = pair_idx % pairs_per_row;
  const std::uint32_t rem0 = pair_idx / pairs_per_row;
  const std::uint32_t row = rem0 % p.rows;
  const std::uint32_t rem1 = rem0 / p.rows;
  const std::uint32_t plane = rem1 % p.planes;
  const std::uint32_t batch = rem1 / p.planes;

  const std::uint32_t ids_plane = plane % p.ids_planes;
  const std::uint32_t ids_batch = batch % p.ids_batches;
  const std::uint64_t id_off = row * p.ids_nb0 + ids_plane * p.ids_nb1 + ids_batch * p.ids_nb2;
  const std::int64_t dst_row = p.ids64 ? static_cast<const std::int64_t*>(p.ids)[id_off]
                                       : static_cast<const std::int32_t*>(p.ids)[id_off];

  const float* v_row = p.values + row * p.val_nb1 + plane * p.val_nb2 + batch * p.val_nb3;
  const float2 fv = reinterpret_cast<const float2*>(v_row)[col2];
  std::uint8_t* d_row = p.dst + dst_row * p.dst_nb1 + plane * p.dst_nb2 + batch * p.dst_nb3;
  reinterpret_cast<std::uint16_t*>(d_row)[col2] = Float2ToFp8x2(fv);
}

// ------------------------------------------------------------- KvDecodeFp8F16

__global__ void KvDecodeFp8F16Kernel(const std::uint16_t* __restrict__ src,
                                     __half2* __restrict__ dst, std::uint32_t pairs) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pairs) return;
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(src[i], __NV_E4M3);
  dst[i] = *reinterpret_cast<const __half2*>(&h);
}

// ------------------------------------------------------------ FlashAttnVecFp8

struct FlashAttnFp8Args {
  const char* q;
  const char* k;
  const char* v;
  const __half* mask;
  const float* sinks;
  float* out;
  float* partial;  // split-K buffer when splits > 1
  std::uint64_t q_nb1;
  std::uint64_t q_nb2;
  std::uint64_t k_nb1;
  std::uint64_t k_nb2;
  std::uint64_t v_nb1;
  std::uint64_t v_nb2;
  std::uint64_t mask_row_elems;
  std::uint32_t rows;
  std::uint32_t heads;
  std::uint32_t gqa_ratio;
  std::uint32_t cells;
  std::uint32_t splits;
  float scale;
  float softcap;
};

template <int D, bool kHasSoftcap>
__global__ void FlashAttnVecFp8Kernel(const __grid_constant__ FlashAttnFp8Args a) {
  constexpr int kElemsPerLane = D / 32;
  constexpr int kPairsPerLane = kElemsPerLane / 2;

  const std::uint32_t head = blockIdx.x;
  const std::uint32_t row = blockIdx.y;
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t kv_head = head / a.gqa_ratio;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  // Load Q[head, row] once into registers (pre-scaled by a.scale).
  const float* q_ptr = reinterpret_cast<const float*>(a.q + row * a.q_nb1 + head * a.q_nb2);
  float q_reg[kElemsPerLane];
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    q_reg[i] = q_ptr[lane * kElemsPerLane + i] * a.scale;
  }

  const std::uint32_t cells_per_split = (a.cells + a.splits - 1) / a.splits;
  const std::uint32_t c_begin = split * cells_per_split;
  const std::uint32_t c_end = min(c_begin + cells_per_split, a.cells);

  const char* k_head = a.k + kv_head * a.k_nb2;
  const char* v_head = a.v + kv_head * a.v_nb2;
  const __half* mask_row = a.mask + row * a.mask_row_elems;

  float m_val = -INFINITY;
  float l_val = 0.0F;
  float acc[kElemsPerLane];
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    acc[i] = 0.0F;
  }

  const float inv_softcap = kHasSoftcap ? (1.0F / a.softcap) : 0.0F;

  for (std::uint32_t c = c_begin + warp; c < c_end; c += kAttnWarps) {
    const float m_bias = __half2float(mask_row[c]);
    if (isinf(m_bias) && m_bias < 0.0F) {
      continue;
    }

    const auto* k_row = reinterpret_cast<const std::uint16_t*>(k_head + c * a.k_nb1);
    float dot = 0.0F;
#pragma unroll
    for (int p = 0; p < kPairsPerLane; ++p) {
      const float2 kv = Fp8x2ToFloat2(k_row[lane * kPairsPerLane + p]);
      dot = fmaf(q_reg[2 * p], kv.x, dot);
      dot = fmaf(q_reg[2 * p + 1], kv.y, dot);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
    }

    float score = dot;
    if constexpr (kHasSoftcap) {
      score = a.softcap * tanhf(score * inv_softcap);
    }
    score += m_bias;

    const float m_new = fmaxf(m_val, score);
    const float exp_old = isinf(m_val) ? 0.0F : expf(m_val - m_new);
    const float exp_cur = expf(score - m_new);
    l_val = l_val * exp_old + exp_cur;
    m_val = m_new;

    const auto* v_row = reinterpret_cast<const std::uint16_t*>(v_head + c * a.v_nb1);
#pragma unroll
    for (int p = 0; p < kPairsPerLane; ++p) {
      const float2 vv = Fp8x2ToFloat2(v_row[lane * kPairsPerLane + p]);
      acc[2 * p] = fmaf(exp_cur, vv.x, acc[2 * p] * exp_old);
      acc[2 * p + 1] = fmaf(exp_cur, vv.y, acc[2 * p + 1] * exp_old);
    }
  }

  // Merge across the kAttnWarps warps in shared memory.
  __shared__ float smem_m[kAttnWarps];
  __shared__ float smem_l[kAttnWarps];
  __shared__ float smem_acc[kAttnWarps][D];

  if (lane == 0) {
    smem_m[warp] = m_val;
    smem_l[warp] = l_val;
  }
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    smem_acc[warp][lane * kElemsPerLane + i] = acc[i];
  }
  __syncthreads();

  if (warp == 0) {
    float g_m = (a.splits == 1 && a.sinks != nullptr) ? a.sinks[head] : -INFINITY;
#pragma unroll
    for (int w = 0; w < kAttnWarps; ++w) {
      g_m = fmaxf(g_m, smem_m[w]);
    }
    float g_l = (a.splits == 1 && a.sinks != nullptr && !isinf(g_m))
                    ? expf(a.sinks[head] - g_m)
                    : 0.0F;
    float w_scale[kAttnWarps];
#pragma unroll
    for (int w = 0; w < kAttnWarps; ++w) {
      const float s = (smem_l[w] > 0.0F && !isinf(g_m)) ? expf(smem_m[w] - g_m) : 0.0F;
      w_scale[w] = s;
      g_l += smem_l[w] * s;
    }

    if (a.splits == 1) {
      const float inv_l = g_l > 0.0F ? (1.0F / g_l) : 0.0F;
      float* dst = a.out + (row * a.heads + head) * D;
#pragma unroll
      for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane * kElemsPerLane + i;
        float sum = 0.0F;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
          sum = fmaf(smem_acc[w][d], w_scale[w], sum);
        }
        dst[d] = sum * inv_l;
      }
    } else {
      const std::uint64_t slot = ((std::uint64_t{row} * a.heads + head) * a.splits + split);
      float* p_dst = a.partial + slot * (D + 2);
      if (lane == 0) {
        p_dst[0] = g_m;
        p_dst[1] = g_l;
      }
#pragma unroll
      for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane * kElemsPerLane + i;
        float sum = 0.0F;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
          sum = fmaf(smem_acc[w][d], w_scale[w], sum);
        }
        p_dst[2 + d] = sum;
      }
    }
  }
}

template <int D>
__global__ void FlashAttnVecFp8CombineKernel(const float* __restrict__ partial,
                                             const float* __restrict__ sinks,
                                             float* __restrict__ out, std::uint32_t heads,
                                             std::uint32_t splits) {
  constexpr int kElemsPerLane = D / 32;
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t row = blockIdx.y;
  const int lane = threadIdx.x;

  const std::uint64_t base_slot = (std::uint64_t{row} * heads + head) * splits;
  float g_m = sinks != nullptr ? sinks[head] : -INFINITY;
  for (std::uint32_t s = 0; s < splits; ++s) {
    g_m = fmaxf(g_m, partial[(base_slot + s) * (D + 2)]);
  }
  float g_l = (sinks != nullptr && !isinf(g_m)) ? expf(sinks[head] - g_m) : 0.0F;
  float acc[kElemsPerLane];
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) acc[i] = 0.0F;

  for (std::uint32_t s = 0; s < splits; ++s) {
    const float* slot = partial + (base_slot + s) * (D + 2);
    const float sm = slot[0];
    const float sl = slot[1];
    if (sl <= 0.0F || isinf(g_m)) continue;
    const float sc = expf(sm - g_m);
    g_l += sl * sc;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
      acc[i] = fmaf(slot[2 + lane * kElemsPerLane + i], sc, acc[i]);
    }
  }

  const float inv_l = g_l > 0.0F ? (1.0F / g_l) : 0.0F;
  float* dst = out + (std::uint64_t{row} * heads + head) * D;
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    dst[lane * kElemsPerLane + i] = acc[i] * inv_l;
  }
}

template <int D>
void LaunchAttnDim(const FlashAttnFp8Args& args, bool has_softcap, cudaStream_t stream) {
  const dim3 grid(args.heads, args.rows, args.splits);
  if (has_softcap) {
    FlashAttnVecFp8Kernel<D, true><<<grid, kAttnThreads, 0, stream>>>(args);
  } else {
    FlashAttnVecFp8Kernel<D, false><<<grid, kAttnThreads, 0, stream>>>(args);
  }
  if (args.splits > 1) {
    const dim3 cgrid(args.heads, args.rows, 1);
    FlashAttnVecFp8CombineKernel<D>
        <<<cgrid, 32, 0, stream>>>(args.partial, args.sinks, args.out, args.heads, args.splits);
  }
}

}  // namespace

std::expected<void, KernelFailure> SetRowsFp8(LaunchContext& launch, ggml_tensor* node) {
  if (auto ok = CheckSetRowsFp8(node); !ok) return std::unexpected(ok.error());
  const ggml_tensor* values = node->src[0];
  const ggml_tensor* ids = node->src[1];
  const std::uint64_t id_elem = ggml_type_size(ids->type);
  const SetRowsFp8Params p{
      .values = static_cast<const float*>(values->data),
      .ids = ids->data,
      .dst = static_cast<std::uint8_t*>(node->data),
      .val_nb1 = values->nb[1] / sizeof(float),
      .val_nb2 = values->nb[2] / sizeof(float),
      .val_nb3 = values->nb[3] / sizeof(float),
      .ids_nb0 = ids->nb[0] / id_elem,
      .ids_nb1 = ids->nb[1] / id_elem,
      .ids_nb2 = ids->nb[2] / id_elem,
      .dst_nb1 = node->nb[1],
      .dst_nb2 = node->nb[2],
      .dst_nb3 = node->nb[3],
      .ne0 = static_cast<std::uint32_t>(values->ne[0]),
      .rows = static_cast<std::uint32_t>(values->ne[1]),
      .planes = static_cast<std::uint32_t>(values->ne[2]),
      .ids_planes = static_cast<std::uint32_t>(ids->ne[1]),
      .ids_batches = static_cast<std::uint32_t>(ids->ne[2]),
      .total = static_cast<std::uint32_t>(ggml_nelements(values)),
      .ids64 = ids->type == GGML_TYPE_I64,
  };
  const bool vec2 = (p.ne0 % 2 == 0) &&
                    (reinterpret_cast<std::uintptr_t>(p.values) % alignof(float2) == 0) &&
                    (values->nb[1] % sizeof(float2) == 0) &&
                    (values->nb[2] % sizeof(float2) == 0) &&
                    (values->nb[3] % sizeof(float2) == 0) &&
                    (reinterpret_cast<std::uintptr_t>(p.dst) % 2 == 0) && (node->nb[1] % 2 == 0) &&
                    (node->nb[2] % 2 == 0) && (node->nb[3] % 2 == 0);
  return launch.Run(base::Bytes(0), [p, vec2](ggml_backend_cuda_context& ctx) {
    if (vec2) {
      const std::uint32_t pairs = p.total >> 1;
      const std::uint32_t blocks = (pairs + kStoreThreads - 1) / kStoreThreads;
      SetRowsFp8Vec2Kernel<<<blocks, kStoreThreads, 0, ctx.stream()>>>(p);
    } else {
      const std::uint32_t blocks = (p.total + kStoreThreads - 1) / kStoreThreads;
      SetRowsFp8Kernel<<<blocks, kStoreThreads, 0, ctx.stream()>>>(p);
    }
  });
}

std::expected<void, KernelFailure> KvDecodeFp8F16(LaunchContext& launch, ggml_tensor* node) {
  if (auto ok = CheckKvDecodeFp8F16(node); !ok) return std::unexpected(ok.error());
  const auto* src = static_cast<const std::uint16_t*>(node->src[0]->data);
  auto* dst = static_cast<__half2*>(node->src[1]->data);
  const auto pairs = static_cast<std::uint32_t>(ggml_nelements(node->src[0]) / 2);
  const std::uint32_t blocks = (pairs + kDecodeThreads - 1) / kDecodeThreads;
  return launch.Run(base::Bytes(0), [src, dst, pairs, blocks](ggml_backend_cuda_context& ctx) {
    KvDecodeFp8F16Kernel<<<blocks, kDecodeThreads, 0, ctx.stream()>>>(src, dst, pairs);
  });
}

std::expected<FlashAttnFp8Plan, KernelFailure> DescribeFlashAttnVecFp8(const LaunchContext& launch,
                                                                       const ggml_tensor* node) {
  if (auto ok = CheckFlashAttnVecFp8(node); !ok) return std::unexpected(ok.error());
  const std::uint64_t heads = static_cast<std::uint64_t>(node->src[0]->ne[2]);
  const std::uint64_t rows = static_cast<std::uint64_t>(node->src[0]->ne[1]);
  const std::uint64_t cells = static_cast<std::uint64_t>(node->src[1]->ne[1]);
  const std::uint64_t head = static_cast<std::uint64_t>(node->src[0]->ne[0]);
  const std::uint64_t base_blocks = heads * rows;
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const std::uint32_t sms = std::max<std::uint32_t>(static_cast<std::uint32_t>(device.nsm), 1U);
  const std::uint64_t target_blocks = std::uint64_t{sms} * 2U;
  std::uint32_t splits = 1;
  if (cells >= 2U * kMinCellsPerSplit && base_blocks < target_blocks) {
    const std::uint64_t by_sm = (target_blocks + base_blocks - 1) / base_blocks;
    const std::uint64_t by_cells = cells / kMinCellsPerSplit;
    splits = static_cast<std::uint32_t>(
        std::min<std::uint64_t>({by_sm, by_cells, std::uint64_t{kMaxFp8Splits}}));
    if (splits < 1) splits = 1;
  }
  std::uint64_t pool_bytes = 0;
  if (splits > 1) {
    // Per (row, head, split): float2(max, sum) + float[D] partial accumulator.
    const std::uint64_t per_split_floats = head + 2U;
    const std::uint64_t total_bytes = base_blocks * splits * per_split_floats * sizeof(float);
    pool_bytes = ((total_bytes + 255U) / 256U) * 256U;
  }
  return FlashAttnFp8Plan{.splits = splits, .pool_bytes = pool_bytes};
}

std::expected<FlashAttnPlan, KernelFailure> PlanFlashAttnVecFp8(const LaunchContext& launch,
                                                                const ggml_tensor* node) {
  auto described = DescribeFlashAttnVecFp8(launch, node);
  if (!described) return std::unexpected(described.error());
  return FlashAttnPlan{.scratch = described->pool_bytes};
}

std::expected<void, KernelFailure> FlashAttnVecFp8(LaunchContext& launch, ggml_tensor* node) {
  auto plan = DescribeFlashAttnVecFp8(launch, node);
  if (!plan) return std::unexpected(plan.error());
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  const ggml_tensor* sinks = node->src[4];
  float scale = 0.0F;
  float softcap = 0.0F;
  std::memcpy(&scale, &node->op_params[0], sizeof(float));
  std::memcpy(&softcap, &node->op_params[2], sizeof(float));
  const std::int64_t head = q->ne[0];
  FlashAttnFp8Args args{
      .q = static_cast<const char*>(q->data),
      .k = static_cast<const char*>(k->data),
      .v = static_cast<const char*>(v->data),
      .mask = static_cast<const __half*>(mask->data),
      .sinks = sinks != nullptr ? static_cast<const float*>(sinks->data) : nullptr,
      .out = static_cast<float*>(node->data),
      .partial = nullptr,
      .q_nb1 = q->nb[1],
      .q_nb2 = q->nb[2],
      .k_nb1 = k->nb[1],
      .k_nb2 = k->nb[2],
      .v_nb1 = v->nb[1],
      .v_nb2 = v->nb[2],
      .mask_row_elems = mask->nb[1] / sizeof(__half),
      .rows = static_cast<std::uint32_t>(q->ne[1]),
      .heads = static_cast<std::uint32_t>(q->ne[2]),
      .gqa_ratio = static_cast<std::uint32_t>(q->ne[2] / k->ne[2]),
      .cells = static_cast<std::uint32_t>(k->ne[1]),
      .splits = plan->splits,
      .scale = scale,
      .softcap = softcap,
  };
  const bool has_softcap = softcap > 0.0F;
  return launch.Run(
      base::Bytes(plan->pool_bytes),
      [args, head, has_softcap, pool_bytes = plan->pool_bytes](ggml_backend_cuda_context& ctx) {
        FlashAttnFp8Args run_args = args;
        ggml_cuda_pool_alloc<float> scratch_alloc(ctx.pool(), pool_bytes / sizeof(float));
        if (pool_bytes > 0) {
          run_args.partial = scratch_alloc.get();
        }
        switch (head) {
          case 64:
            LaunchAttnDim<64>(run_args, has_softcap, ctx.stream());
            break;
          case 128:
            LaunchAttnDim<128>(run_args, has_softcap, ctx.stream());
            break;
          case 256:
            LaunchAttnDim<256>(run_args, has_softcap, ctx.stream());
            break;
          case 512:
            LaunchAttnDim<512>(run_args, has_softcap, ctx.stream());
            break;
          default:
            break;
        }
      });
}

}  // namespace llmp::kernels::ggml
