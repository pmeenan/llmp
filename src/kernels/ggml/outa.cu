// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>

#include "base/bytes.h"
#include "common.cuh"
#include "dequantize.cuh"
#include "kernels/ggml/ds4_product_raw.h"
#include "kernels/ggml/ggml_support.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/outa.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {

constexpr std::uint64_t kShared = ((2ULL * 128) + (2ULL * 128)) * (32 + 8) * 2;

struct OutAScratchLayout {
  std::uint64_t blocks = 0;
  std::uint64_t scales_bytes = 0;
  std::uint64_t codes_bytes = 0;
  std::uint64_t table_bytes = 0;
  std::uint64_t total_bytes = 0;
};

OutAScratchLayout ScratchLayoutOf(const ggml_tensor* node, const Dsv4OutAParams& p) {
  const auto* w = node->src[0];
  const auto* x = node->src[1];
  const auto per = static_cast<std::uint64_t>(w->ne[0]);
  const auto o_rank = static_cast<std::uint64_t>(w->ne[1]);
  const auto groups = static_cast<std::uint64_t>(w->ne[2]);
  const auto rows = static_cast<std::uint64_t>(x->ne[2]);
  const std::uint64_t blocks = (per / 32) * o_rank * groups;
  const std::uint64_t scales_bytes = blocks * sizeof(std::uint16_t);
  const std::uint64_t codes_bytes = blocks * 32;
  const std::uint64_t table_rows = ((rows + 127) / 128) * 128;
  const std::uint64_t table_bytes = table_rows * p.dims * sizeof(float);
  return {.blocks = blocks,
          .scales_bytes = scales_bytes,
          .codes_bytes = codes_bytes,
          .table_bytes = table_bytes,
          .total_bytes = scales_bytes + codes_bytes + table_bytes};
}

bool CanUseDs4Product(const LaunchContext& launch, const ggml_tensor* node,
                      const Dsv4OutAParams& p) {
  const auto* w = node->src[0];
  const auto* x = node->src[1];
  return w->type == GGML_TYPE_Q8_0 && detail::Aligned(x, 16) && detail::Aligned(node, 16) &&
         Dsv4OutASupported(launch) &&
         ds4_product::OutAFits(
             static_cast<std::uint64_t>(w->ne[0]), static_cast<std::uint64_t>(w->ne[1]),
             static_cast<std::uint64_t>(w->ne[2]), static_cast<std::uint64_t>(x->ne[0]),
             static_cast<std::uint64_t>(x->ne[1]), p.dims, p.offset);
}

// Only a byte-layout conversion: raw Q8_0 scales and signed codes retain
// every bit. The staged F16/HMMA arithmetic is the qualified product core.
__global__ void PackOutA(const std::uint16_t* raw, std::uint16_t* scales, std::int8_t* codes,
                         std::uint64_t blocks) {
  const auto block = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (block >= blocks) return;
  scales[block] = raw[block * 17];
  const auto* source = reinterpret_cast<const std::int8_t*>(raw + (block * 17) + 1);
  for (std::uint32_t j = 0; j < 32; ++j) codes[(block * 32) + j] = source[j];
}

// The same bytes, coalesced: each thread moves one of a block's seventeen
// 16-bit words (the F16 scale, then sixteen code pairs).
__global__ void PackOutAFast(const std::uint16_t* __restrict__ raw,
                             std::uint16_t* __restrict__ scales, std::uint16_t* __restrict__ codes,
                             std::uint64_t blocks) {
  const auto word = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (word >= blocks * 17) return;
  const std::uint64_t block = word / 17;
  const std::uint64_t k = word - (block * 17);
  const std::uint16_t value = raw[word];
  if (k == 0) {
    scales[block] = value;
  } else {
    codes[(block * 16) + k - 1] = value;
  }
}

bool WorkspaceOverlaps(const LaunchContext& launch, const ggml_tensor* node,
                       std::uint64_t scratch_bytes) {
  // The run's scratch is the first scratch_bytes bytes of the selected lane's
  // pool, which the pool hands out from its base (empty between runs).
  const auto base = launch.scratch_base();
  const std::array<const ggml_tensor*, 4> operands = {node, node->src[0], node->src[1],
                                                      node->src[2]};
  // NOLINTNEXTLINE(readability-use-anyofallof): explicit bounded overlap checks.
  for (const auto* tensor : operands) {
    const auto address = reinterpret_cast<std::uintptr_t>(tensor->data);
    const auto extent = detail::Extent(tensor);
    if (!extent || (base >= address ? base - address < *extent : address - base < scratch_bytes)) {
      return true;
    }
  }
  return false;
}

__device__ __forceinline__ float WarpSum(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset, 32);
  }
  return x;
}

template <ggml_type kType>
__device__ __forceinline__ float QRowValue(const void* row, int j) {
  if constexpr (kType == GGML_TYPE_F32) {
    return static_cast<const float*>(row)[j];
  } else if constexpr (kType == GGML_TYPE_F16) {
    return __half2float(static_cast<const half*>(row)[j]);
  } else if constexpr (kType == GGML_TYPE_BF16) {
    return __bfloat162float(static_cast<const __nv_bfloat16*>(row)[j]);
  } else {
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
}

template <ggml_type kType>
__global__ void OutAGenericKernel(const void* __restrict__ w_data, std::uint64_t w_nb1,
                                  std::uint64_t w_nb2, const float* __restrict__ heads,
                                  const std::int32_t* __restrict__ positions,
                                  float* __restrict__ low, std::uint64_t per, std::uint64_t o_rank,
                                  std::uint64_t groups, std::uint64_t head_dim,
                                  std::uint64_t heads_count, std::uint64_t rows,
                                  std::uint64_t padded_rows, std::uint32_t p_dims,
                                  std::uint32_t p_offset, float p_base, float p_scale,
                                  float p_extension, float corr0, float corr1, float mscale_ext) {
  constexpr std::uint64_t kRowTile = 8;
  constexpr std::uint64_t kWarpsPerBlock = 8;
  constexpr std::uint32_t kMaxCachedPairs = 256;
  // NOLINTNEXTLINE(modernize-avoid-c-arrays)
  __shared__ float2 shared_cs[kRowTile][kMaxCachedPairs];

  const std::uint64_t out_cols = o_rank * groups;
  const std::uint64_t row_tiles = (padded_rows + kRowTile - 1) / kRowTile;
  const std::uint64_t col_tiles = (out_cols + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const std::uint64_t total_cta_tiles = row_tiles * col_tiles;
  const std::uint64_t warp_in_block = threadIdx.x / 32;
  const unsigned int lane = threadIdx.x & 31;
  const std::uint64_t heads_per_group = per / head_dim;
  const std::uint32_t pairs = p_dims / 2;
  std::uint64_t cached_tile_row = UINT64_MAX;

  for (std::uint64_t cta_tile = blockIdx.x; cta_tile < total_cta_tiles; cta_tile += gridDim.x) {
    const std::uint64_t tile_row = cta_tile / col_tiles;
    const std::uint64_t out_col = (cta_tile % col_tiles) * kWarpsPerBlock + warp_in_block;
    const std::uint64_t row_base = tile_row * kRowTile;

    std::uint32_t active_rows = 0;
    std::int32_t pos_t[kRowTile]{};
    float acc[kRowTile]{};
    for (std::uint64_t r = 0; r < kRowTile; ++r) {
      const std::uint64_t row = row_base + r;
      if (row < rows) {
        pos_t[r] = positions[row];
        active_rows = static_cast<std::uint32_t>(r + 1);
      } else if (row < padded_rows && out_col < out_cols && lane == 0) {
        low[row * out_cols + out_col] = 0.0f;
      }
    }

    if (pairs <= kMaxCachedPairs && tile_row != cached_tile_row) {
      __syncthreads();
      const std::uint32_t total_pairs = active_rows * pairs;
      for (std::uint32_t idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
        const std::uint32_t r = idx / pairs;
        const std::uint32_t pair_idx = idx % pairs;
        const std::uint32_t i = pair_idx * 2;
        const float freq = powf(p_base, -static_cast<float>(i) / static_cast<float>(p_dims));
        float ramp = 0.0f;
        if (p_extension != 0.0f) {
          const float y = (static_cast<float>(pair_idx) - corr0) / fmaxf(0.001f, corr1 - corr0);
          ramp = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * p_extension;
        }
        const float theta_extrap = static_cast<float>(pos_t[r]) * freq;
        const float theta_interp = p_scale * theta_extrap;
        const float theta = p_extension != 0.0f
                                ? (theta_interp * (1.0f - ramp) + theta_extrap * ramp)
                                : theta_interp;
        shared_cs[r][pair_idx] = make_float2(cosf(theta) * mscale_ext, -sinf(theta) * mscale_ext);
      }
      __syncthreads();
      cached_tile_row = tile_row;
    }

    if (active_rows == 0 || out_col >= out_cols) {
      continue;
    }

    const std::uint64_t g = out_col / o_rank;
    const std::uint64_t col = out_col % o_rank;
    const auto* row_ptr = static_cast<const char*>(w_data) + (col * w_nb1 + g * w_nb2);

    for (std::uint64_t k = lane; k < per; k += 32) {
      const float w_val = QRowValue<kType>(row_ptr, static_cast<int>(k));
      const std::uint64_t sub_h = k / head_dim;
      const std::uint64_t hd = k % head_dim;
      const std::uint64_t h = g * heads_per_group + sub_h;

      if (hd < p_offset) {
        for (std::uint32_t r = 0; r < active_rows; ++r) {
          const float* head_ptr = heads + (((row_base + r) * heads_count + h) * head_dim);
          acc[r] += w_val * head_ptr[hd];
        }
      } else {
        const std::uint32_t rel = static_cast<std::uint32_t>(hd) - p_offset;
        const std::uint32_t i = rel & ~1u;
        const std::uint32_t pair_idx = i / 2;
        const std::uint32_t pair_base = p_offset + i;
        if (pairs <= kMaxCachedPairs) {
          for (std::uint32_t r = 0; r < active_rows; ++r) {
            const float* head_ptr = heads + (((row_base + r) * heads_count + h) * head_dim);
            const float f0 = head_ptr[pair_base];
            const float f1 = head_ptr[pair_base + 1];
            const float2 cs = shared_cs[r][pair_idx];
            const float rot_x = (rel & 1u) == 0 ? __fmaf_rn(cs.x, f0, -__fmul_rn(cs.y, f1))
                                                : __fmaf_rn(cs.y, f0, __fmul_rn(cs.x, f1));
            acc[r] += w_val * rot_x;
          }
        } else {
          const float freq = powf(p_base, -static_cast<float>(i) / static_cast<float>(p_dims));
          float ramp = 0.0f;
          if (p_extension != 0.0f) {
            const float y = (static_cast<float>(pair_idx) - corr0) / fmaxf(0.001f, corr1 - corr0);
            ramp = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * p_extension;
          }
          for (std::uint32_t r = 0; r < active_rows; ++r) {
            const float* head_ptr = heads + (((row_base + r) * heads_count + h) * head_dim);
            const float f0 = head_ptr[pair_base];
            const float f1 = head_ptr[pair_base + 1];
            const float theta_extrap = static_cast<float>(pos_t[r]) * freq;
            const float theta_interp = p_scale * theta_extrap;
            const float theta = p_extension != 0.0f
                                    ? (theta_interp * (1.0f - ramp) + theta_extrap * ramp)
                                    : theta_interp;
            const float c = cosf(theta) * mscale_ext;
            const float s = -sinf(theta) * mscale_ext;
            const float rot_x = (rel & 1u) == 0 ? __fmaf_rn(c, f0, -__fmul_rn(s, f1))
                                                : __fmaf_rn(s, f0, __fmul_rn(c, f1));
            acc[r] += w_val * rot_x;
          }
        }
      }
    }

    for (std::uint32_t r = 0; r < active_rows; ++r) {
      const float sum = WarpSum(acc[r]);
      if (lane == 0) {
        low[(row_base + r) * out_cols + out_col] = sum;
      }
    }
  }
}

}  // namespace

bool Dsv4OutASupported(const LaunchContext& launch) {
  const auto& info = ggml_cuda_info();
  if (launch.device() < 0 || launch.device() >= info.device_count) return false;
  const auto& d = info.devices[launch.device()];
  // Measured on the GB10: its profile (IntegratedBlockScaledDevice), plus the
  // warp width and shared memory the kernel needs.
  return internal::IntegratedBlockScaledDevice(launch.device()) && d.warp_size == 32 &&
         d.smpbo >= kShared;
}

std::expected<std::uint64_t, KernelFailure> PlanDsv4OutA(const LaunchContext& launch,
                                                         const ggml_tensor* node) {
  if (auto checked = CheckDsv4OutA(node); !checked) return std::unexpected(checked.error());
  const auto p = Dsv4OutAParamsOf(node);
  if (CanUseDs4Product(launch, node, p)) {
    return ScratchLayoutOf(node, p).total_bytes;
  }
  const auto& info = ggml_cuda_info();
  if (launch.device() < 0 || launch.device() >= info.device_count ||
      info.devices[launch.device()].warp_size != 32) {
    return detail::Rejected("generic output-A requires 32-thread warps");
  }
  return 0;
}

std::expected<void, KernelFailure> RunDsv4OutA(LaunchContext& launch, ggml_tensor* node,
                                               bool fast_pack) {
  auto planned = PlanDsv4OutA(launch, node);
  if (!planned) return std::unexpected(planned.error());
  const auto p = Dsv4OutAParamsOf(node);
  if (CanUseDs4Product(launch, node, p)) {
    const auto layout = ScratchLayoutOf(node, p);
    if (WorkspaceOverlaps(launch, node, layout.total_bytes))
      return detail::Rejected("DeepSeek output-A scratch overlaps an operand");
    const ds4_product::Rope rope = {
        .positions = static_cast<const std::int32_t*>(node->src[2]->data),
        .original_context = static_cast<std::uint32_t>(p.original_context),
        .rotary = p.dims,
        .base = p.base,
        .scale = p.scale,
        .extension = p.extension,
        .attention = p.attention,
        .beta_fast = p.beta_fast,
        .beta_slow = p.beta_slow,
        .inverse = true};
    return launch.Run(base::Bytes(*planned), [node, rope, fast_pack, layout](auto& context) {
      ggml_cuda_pool_alloc<std::byte> scratch(context.pool(),
                                              static_cast<std::size_t>(layout.total_bytes));
      auto* bytes = scratch.get();
      auto* scales = reinterpret_cast<std::uint16_t*>(bytes);
      auto* codes = reinterpret_cast<std::int8_t*>(bytes + layout.scales_bytes);
      auto* table = bytes + layout.scales_bytes + layout.codes_bytes;
      if (fast_pack) {
        PackOutAFast<<<static_cast<unsigned>(((layout.blocks * 17) + 255) / 256), 256, 0,
                       context.stream()>>>(static_cast<const std::uint16_t*>(node->src[0]->data),
                                           scales, reinterpret_cast<std::uint16_t*>(codes),
                                           layout.blocks);
      } else {
        PackOutA<<<static_cast<unsigned>((layout.blocks + 255) / 256), 256, 0, context.stream()>>>(
            static_cast<const std::uint16_t*>(node->src[0]->data), scales, codes, layout.blocks);
      }
      CUDA_CHECK(cudaGetLastError());
      if (internal::CudaErrorPending()) return;
      const auto rows = static_cast<std::uint32_t>(node->src[1]->ne[2]);
      CUDA_CHECK(ds4_product::OutA(scales, codes, static_cast<const float*>(node->src[1]->data),
                                   static_cast<float*>(node->data), table, nullptr, rows, rope,
                                   context.stream()));
    });
  }

  std::array<float, 2> corr{};
  if (p.extension != 0.0f) {
    ggml_rope_yarn_corr_dims(static_cast<int>(p.dims), p.original_context, p.base, p.beta_fast,
                             p.beta_slow, /*truncate=*/true, corr.data());
  }
  const float corr0 = corr[0];
  const float corr1 = corr[1];
  const float mscale_ext =
      (p.extension != 0.0f) ? p.attention * (1.0f + 0.1f * logf(1.0f / p.scale)) : p.attention;

  const auto* w = node->src[0];
  const auto* x = node->src[1];
  const auto* pos = node->src[2];

  const void* w_data = w->data;
  const std::uint64_t w_nb1 = w->nb[1];
  const std::uint64_t w_nb2 = w->nb[2];
  const auto* heads = static_cast<const float*>(x->data);
  const auto* positions = static_cast<const std::int32_t*>(pos->data);
  auto* low = static_cast<float*>(node->data);

  const auto per = static_cast<std::uint64_t>(w->ne[0]);
  const auto o_rank = static_cast<std::uint64_t>(w->ne[1]);
  const auto groups = static_cast<std::uint64_t>(w->ne[2]);
  const auto head_dim = static_cast<std::uint64_t>(x->ne[0]);
  const auto heads_count = static_cast<std::uint64_t>(x->ne[1]);
  const auto rows = static_cast<std::uint64_t>(x->ne[2]);
  const auto padded_rows = static_cast<std::uint64_t>(node->ne[1]);

  const std::uint64_t out_cols = o_rank * groups;
  const std::uint64_t row_tiles = (padded_rows + 7) / 8;
  const std::uint64_t total_tiles = row_tiles * out_cols;
  const unsigned blocks = static_cast<unsigned>(
      std::clamp((total_tiles + 7) / 8, std::uint64_t{1}, std::uint64_t{65535}));

  const auto w_type = w->type;

  return launch.Run(base::Bytes(0), [=](auto& context) {
    auto stream = context.stream();
    switch (w_type) {
      case GGML_TYPE_F32:
        OutAGenericKernel<GGML_TYPE_F32><<<blocks, 256, 0, stream>>>(
            w_data, w_nb1, w_nb2, heads, positions, low, per, o_rank, groups, head_dim, heads_count,
            rows, padded_rows, p.dims, p.offset, p.base, p.scale, p.extension, corr0, corr1,
            mscale_ext);
        break;
      case GGML_TYPE_F16:
        OutAGenericKernel<GGML_TYPE_F16><<<blocks, 256, 0, stream>>>(
            w_data, w_nb1, w_nb2, heads, positions, low, per, o_rank, groups, head_dim, heads_count,
            rows, padded_rows, p.dims, p.offset, p.base, p.scale, p.extension, corr0, corr1,
            mscale_ext);
        break;
      case GGML_TYPE_BF16:
        OutAGenericKernel<GGML_TYPE_BF16><<<blocks, 256, 0, stream>>>(
            w_data, w_nb1, w_nb2, heads, positions, low, per, o_rank, groups, head_dim, heads_count,
            rows, padded_rows, p.dims, p.offset, p.base, p.scale, p.extension, corr0, corr1,
            mscale_ext);
        break;
      case GGML_TYPE_Q8_0:
        OutAGenericKernel<GGML_TYPE_Q8_0><<<blocks, 256, 0, stream>>>(
            w_data, w_nb1, w_nb2, heads, positions, low, per, o_rank, groups, head_dim, heads_count,
            rows, padded_rows, p.dims, p.offset, p.base, p.scale, p.extension, corr0, corr1,
            mscale_ext);
        break;
      case GGML_TYPE_Q4_0:
        OutAGenericKernel<GGML_TYPE_Q4_0><<<blocks, 256, 0, stream>>>(
            w_data, w_nb1, w_nb2, heads, positions, low, per, o_rank, groups, head_dim, heads_count,
            rows, padded_rows, p.dims, p.offset, p.base, p.scale, p.extension, corr0, corr1,
            mscale_ext);
        break;
      case GGML_TYPE_Q4_1:
        OutAGenericKernel<GGML_TYPE_Q4_1><<<blocks, 256, 0, stream>>>(
            w_data, w_nb1, w_nb2, heads, positions, low, per, o_rank, groups, head_dim, heads_count,
            rows, padded_rows, p.dims, p.offset, p.base, p.scale, p.extension, corr0, corr1,
            mscale_ext);
        break;
      case GGML_TYPE_Q5_0:
        OutAGenericKernel<GGML_TYPE_Q5_0><<<blocks, 256, 0, stream>>>(
            w_data, w_nb1, w_nb2, heads, positions, low, per, o_rank, groups, head_dim, heads_count,
            rows, padded_rows, p.dims, p.offset, p.base, p.scale, p.extension, corr0, corr1,
            mscale_ext);
        break;
      case GGML_TYPE_Q5_1:
        OutAGenericKernel<GGML_TYPE_Q5_1><<<blocks, 256, 0, stream>>>(
            w_data, w_nb1, w_nb2, heads, positions, low, per, o_rank, groups, head_dim, heads_count,
            rows, padded_rows, p.dims, p.offset, p.base, p.scale, p.extension, corr0, corr1,
            mscale_ext);
        break;
      case GGML_TYPE_IQ4_NL:
        OutAGenericKernel<GGML_TYPE_IQ4_NL><<<blocks, 256, 0, stream>>>(
            w_data, w_nb1, w_nb2, heads, positions, low, per, o_rank, groups, head_dim, heads_count,
            rows, padded_rows, p.dims, p.offset, p.base, p.scale, p.extension, corr0, corr1,
            mscale_ext);
        break;
      default:
        break;
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

}  // namespace llmp::kernels::ggml
