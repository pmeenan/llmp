// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>

#include "base/bytes.h"
#include "base/check.h"
#include "common.cuh"
#include "cpy.cuh"
#include "fill.cuh"
#include "kernels/ggml/attention_f32.h"
#include "kernels/ggml/fattn_mma.h"
#include "kernels/ggml/ggml_support.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/validate.h"
#include "kernels/ggml/validate_ext.h"
#include "kernels/ggml/validate_util.h"
namespace llmp::kernels::ggml {
namespace {
struct PackedAttention {
  std::array<ggml_tensor, 3> padded{}, real{};
  ggml_tensor output{};
};
void Packed(ggml_tensor& t, std::array<std::int64_t, 4> dims, void* data, float fill) {
  t = {};
  t.type = GGML_TYPE_F16;
  t.op = GGML_OP_FILL;
  t.data = data;
  std::memcpy(t.op_params, &fill, sizeof(fill));
  std::size_t stride = sizeof(ggml_fp16_t);
  for (std::size_t i = 0; i < dims.size(); ++i) {
    t.ne[i] = dims[i];
    t.nb[i] = stride;
    stride *= static_cast<std::size_t>(dims[i]);
  }
}
void Make(PackedAttention& a, const ggml_tensor* node, const AttentionF32Plan& p,
          std::byte* scratch) {
  const auto cells = static_cast<std::int64_t>(p.cells);
  const auto rows = static_cast<std::int64_t>(p.rows);
  Packed(a.padded[0], {128, cells, node->src[1]->ne[2], 1}, scratch, 0);
  Packed(a.padded[1], {128, cells, node->src[2]->ne[2], 1}, scratch + p.kv_bytes, 0);
  Packed(a.padded[2], {cells, rows, 1, 1}, scratch + 2 * p.kv_bytes,
         -std::numeric_limits<float>::infinity());
  for (std::size_t i = 0; i < a.real.size(); ++i) {
    a.real[i] = a.padded[i];
    // Same number/order of real elements as the source; padded row/head
    // pitches stay intact. Existing scalar cpy converts to those addresses.
    for (int d = 0; d < GGML_MAX_DIMS; ++d) a.real[i].ne[d] = node->src[i + 1]->ne[d];
  }
  a.output = *node;
  for (std::size_t i = 0; i < a.padded.size(); ++i) a.output.src[i + 1] = &a.padded[i];
}
std::expected<FlashAttnMmaPlan, KernelFailure> Physical(const LaunchContext& launch,
                                                        const ggml_tensor* node,
                                                        const AttentionF32Plan& plan,
                                                        std::byte* scratch) {
  PackedAttention packed;
  Make(packed, node, plan, scratch);
  for (const auto& t : packed.padded)
    if (auto check = CheckFill(&t); !check) return std::unexpected(check.error());
  return PlanFlashAttnMma128(launch, &packed.output);
}
template <typename SrcT>
__global__ void PackAttentionKvContigKernel(const char* __restrict__ src, half* __restrict__ dst,
                                            std::int64_t real_cols, std::int64_t padded_cols,
                                            std::int64_t heads, std::size_t nb1, std::size_t nb2) {
  const int d = threadIdx.x * 4;
  const std::int64_t col = blockIdx.x;
  const std::int64_t head = static_cast<std::int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (col >= padded_cols || head >= heads) return;
  uint2 packed = make_uint2(0U, 0U);
  if (col < real_cols) {
    const auto* row = reinterpret_cast<const SrcT*>(src + static_cast<std::size_t>(col) * nb1 +
                                                    static_cast<std::size_t>(head) * nb2);
    if constexpr (std::is_same_v<SrcT, nv_bfloat16>) {
      const nv_bfloat162 b0 = *reinterpret_cast<const nv_bfloat162*>(row + d);
      const nv_bfloat162 b1 = *reinterpret_cast<const nv_bfloat162*>(row + d + 2);
      const float2 f0 = __bfloat1622float2(b0);
      const float2 f1 = __bfloat1622float2(b1);
      const half2 lo = __floats2half2_rn(f0.x, f0.y);
      const half2 hi = __floats2half2_rn(f1.x, f1.y);
      packed.x = *reinterpret_cast<const unsigned int*>(&lo);
      packed.y = *reinterpret_cast<const unsigned int*>(&hi);
    } else {
      const float4 f4 = *reinterpret_cast<const float4*>(row + d);
      const half2 lo = __floats2half2_rn(f4.x, f4.y);
      const half2 hi = __floats2half2_rn(f4.z, f4.w);
      packed.x = *reinterpret_cast<const unsigned int*>(&lo);
      packed.y = *reinterpret_cast<const unsigned int*>(&hi);
    }
  }
  *reinterpret_cast<uint2*>(dst + d + 128 * (col + padded_cols * head)) = packed;
}

__global__ void PackAttentionKvTiledKernel(const char* __restrict__ src, half* __restrict__ dst,
                                           std::int64_t real_cols, std::int64_t padded_cols,
                                           std::size_t nb0, std::size_t nb1, std::size_t nb2) {
  __shared__ half tile[32][33];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const std::int64_t base_col = static_cast<std::int64_t>(blockIdx.x) * 32;
  const std::int64_t base_d = static_cast<std::int64_t>(blockIdx.y) * 32;
  const std::int64_t head = blockIdx.z;
  const char* head_src = src + static_cast<std::size_t>(head) * nb2;
  for (int j = 0; j < 32; j += 8) {
    const std::int64_t d = base_d + ty + j;
    const std::int64_t col = base_col + tx;
    half val = __float2half(0.0f);
    if (d < 128 && col < real_cols) {
      const float f = *reinterpret_cast<const float*>(head_src + static_cast<std::size_t>(d) * nb0 +
                                                      static_cast<std::size_t>(col) * nb1);
      val = __float2half(f);
    }
    tile[ty + j][tx] = val;
  }
  __syncthreads();
  for (int j = 0; j < 32; j += 8) {
    const std::int64_t col = base_col + ty + j;
    const std::int64_t d = base_d + tx;
    if (col < padded_cols && d < 128) {
      dst[d + 128 * (col + padded_cols * head)] = tile[tx][ty + j];
    }
  }
}

__global__ void PackAttentionMaskKernel(const char* __restrict__ src, half* __restrict__ dst,
                                        std::int64_t real_cols, std::int64_t real_rows,
                                        std::int64_t padded_cols, std::int64_t padded_rows,
                                        std::size_t nb0, std::size_t nb1) {
  const std::int64_t row = blockIdx.x;
  if (row >= padded_rows) return;
  half* row_dst = dst + padded_cols * row;
  if (row >= real_rows) {
    if (threadIdx.x == 0) {
      *reinterpret_cast<std::uint16_t*>(row_dst) = 0x8000U;
    }
    return;
  }
  const char* row_src = src + static_cast<std::size_t>(row) * nb1;
  int any_nonzero = 0;
  if (nb0 == sizeof(float)) {
    const auto* f_src = reinterpret_cast<const float*>(row_src);
    for (std::int64_t col = threadIdx.x; col < real_cols; col += 256) {
      if (f_src[col] != 0.0f) {
        any_nonzero = 1;
        break;
      }
    }
  } else {
    for (std::int64_t col = threadIdx.x; col < real_cols; col += 256) {
      const float f =
          *reinterpret_cast<const float*>(row_src + static_cast<std::size_t>(col) * nb0);
      if (f != 0.0f) {
        any_nonzero = 1;
        break;
      }
    }
  }
  if (__syncthreads_or(any_nonzero) == 0) {
    if (threadIdx.x == 0) {
      *reinterpret_cast<std::uint16_t*>(row_dst) = 0x8000U;
    }
    return;
  }
  for (std::int64_t col = threadIdx.x; col < padded_cols; col += 256) {
    half val = __float2half(-INFINITY);
    if (col < real_cols) {
      const float f =
          *reinterpret_cast<const float*>(row_src + static_cast<std::size_t>(col) * nb0);
      val = (f == 0.0f) ? __ushort_as_half(0x0000U) : __float2half(f);
    }
    row_dst[col] = val;
  }
}

void LaunchPackAttentionKv(cudaStream_t stream, const ggml_tensor* src, ggml_tensor& dst,
                           bool src_is_bf16 = false) {
  const auto real_cols = src->ne[1];
  const auto padded_cols = dst.ne[1];
  const auto heads = dst.ne[2];
  auto* out = reinterpret_cast<half*>(dst.data);
  const auto* in = static_cast<const char*>(src->data);
  if (src_is_bf16) {
    const dim3 block(32, 8, 1);
    const dim3 grid(static_cast<unsigned>(padded_cols), static_cast<unsigned>((heads + 7) / 8), 1);
    PackAttentionKvContigKernel<nv_bfloat16><<<grid, block, 0, stream>>>(
        in, out, real_cols, padded_cols, heads, src->nb[1] / 2, src->nb[2] / 2);
  } else if (src->nb[0] == sizeof(float) && reinterpret_cast<std::uintptr_t>(src->data) % 16 == 0 &&
             src->nb[1] % 16 == 0 && src->nb[2] % 16 == 0) {
    // The contiguous kernel loads float4 rows; any view that is only
    // element-aligned (CheckAttentionF32's bound) takes the tiled kernel.
    const dim3 block(32, 8, 1);
    const dim3 grid(static_cast<unsigned>(padded_cols), static_cast<unsigned>((heads + 7) / 8), 1);
    PackAttentionKvContigKernel<float><<<grid, block, 0, stream>>>(in, out, real_cols, padded_cols,
                                                                   heads, src->nb[1], src->nb[2]);
  } else {
    const dim3 block(32, 8, 1);
    const dim3 grid(static_cast<unsigned>((padded_cols + 31) / 32), 4U,
                    static_cast<unsigned>(heads));
    PackAttentionKvTiledKernel<<<grid, block, 0, stream>>>(in, out, real_cols, padded_cols,
                                                           src->nb[0], src->nb[1], src->nb[2]);
  }
}

void LaunchPackAttentionMask(cudaStream_t stream, const ggml_tensor* src, ggml_tensor& dst) {
  const auto real_cols = src->ne[0];
  const auto real_rows = src->ne[1];
  const auto padded_cols = dst.ne[0];
  const auto padded_rows = dst.ne[1];
  const dim3 block(256, 1, 1);
  const dim3 grid(static_cast<unsigned>(padded_rows), 1, 1);
  PackAttentionMaskKernel<<<grid, block, 0, stream>>>(
      static_cast<const char*>(src->data), reinterpret_cast<half*>(dst.data), real_cols, real_rows,
      padded_cols, padded_rows, src->nb[0], src->nb[1]);
}
constexpr int kF16D = 128;
constexpr int kF16Br = 128;
constexpr int kF16Bc = 64;
constexpr int kF16Warps = kF16Br / 16;
constexpr int kF16Threads = kF16Warps * 32;
constexpr int kF16Chunks = kF16D * 2 / 16;
constexpr int kF16TileBytes = kF16Bc * kF16D * 2;
constexpr int kF16Depth = 2;
constexpr int SmemForF16(int stages) { return stages * 2 * kF16TileBytes; }

__device__ __forceinline__ std::uint32_t SwizzleF16(int row, int chunk) {
  return static_cast<std::uint32_t>(row * kF16Chunks + (chunk ^ (row & 7))) * 16U;
}

__device__ __forceinline__ void CpAsync16F16(std::uint32_t dst, const void* src, bool valid) {
  const int size = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(size));
}
__device__ __forceinline__ void CpAsyncCommitF16() { asm volatile("cp.async.commit_group;\n" ::); }
template <int kPending>
__device__ __forceinline__ void CpAsyncWaitF16() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
}

__device__ __forceinline__ void LdMatrixX4F16(std::uint32_t address, std::uint32_t& r0,
                                              std::uint32_t& r1, std::uint32_t& r2,
                                              std::uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(address));
}
__device__ __forceinline__ void LdMatrixX4TransF16(std::uint32_t address, std::uint32_t& r0,
                                                   std::uint32_t& r1, std::uint32_t& r2,
                                                   std::uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(address));
}

__device__ __forceinline__ void MmaF16(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                       std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint32_t PackF16Pair(float lo, float hi) {
  const half2 h2 = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h2);
}

template <int kStages, bool kQIsF16 = false, bool kOutIsBf16 = false>
__global__ void __launch_bounds__(kF16Threads, 1)
    FlashForwardF16Kernel(const void* __restrict__ q, const half* __restrict__ k,
                          const half* __restrict__ v, const half* __restrict__ mask,
                          void* __restrict__ out, int q_rows, int kv_rows, int padded_kv_cols,
                          int heads, float scale) {
  extern __shared__ __align__(128) unsigned char smem[];
  const std::uint32_t base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
  const auto k_smem = [&](int stage) { return base + (stage * kF16TileBytes); };
  const auto v_smem = [&](int stage) { return base + ((kStages + stage) * kF16TileBytes); };
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int group_id = lane >> 2;
  const int tig = lane & 3;
  const int head = static_cast<int>(blockIdx.y);
  const int m0 = static_cast<int>(blockIdx.x) * kF16Br + warp * 16;

  const half* kh = k + static_cast<std::int64_t>(head) * padded_kv_cols * kF16D;
  const half* vh = v + static_cast<std::int64_t>(head) * padded_kv_cols * kF16D;
  const int tiles = (kv_rows + kF16Bc - 1) / kF16Bc;

  auto load_tile = [&](int tile, int stage) {
    const int key0 = tile * kF16Bc;
#pragma unroll
    for (int i = 0; i < kF16Bc * kF16Chunks / kF16Threads; ++i) {
      const int item = tid + i * kF16Threads;
      const int row = item / kF16Chunks;
      const int chunk = item % kF16Chunks;
      const int key = key0 + row;
      const bool valid = key < kv_rows;
      const std::int64_t at = static_cast<std::int64_t>(valid ? key : 0);
      CpAsync16F16(k_smem(stage) + SwizzleF16(row, chunk), kh + at * kF16D + chunk * 8, valid);
      CpAsync16F16(v_smem(stage) + SwizzleF16(row, chunk), vh + at * kF16D + chunk * 8, valid);
    }
    CpAsyncCommitF16();
  };

#pragma unroll
  for (int t = 0; t < kStages - 1; ++t) {
    if (t < tiles) {
      load_tile(t, t);
    } else {
      CpAsyncCommitF16();
    }
  }

  const int r0 = m0 + group_id;
  const int r1 = r0 + 8;
  std::uint32_t qa[8][4];
  if constexpr (kQIsF16) {
    const half* q0 = static_cast<const half*>(q) +
                     (static_cast<std::int64_t>(head) * q_rows + (r0 < q_rows ? r0 : 0)) * kF16D;
    const half* q1 = static_cast<const half*>(q) +
                     (static_cast<std::int64_t>(head) * q_rows + (r1 < q_rows ? r1 : 0)) * kF16D;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const int c = kk * 16 + tig * 2;
      qa[kk][0] = r0 < q_rows ? *reinterpret_cast<const std::uint32_t*>(q0 + c) : 0U;
      qa[kk][1] = r1 < q_rows ? *reinterpret_cast<const std::uint32_t*>(q1 + c) : 0U;
      qa[kk][2] = r0 < q_rows ? *reinterpret_cast<const std::uint32_t*>(q0 + c + 8) : 0U;
      qa[kk][3] = r1 < q_rows ? *reinterpret_cast<const std::uint32_t*>(q1 + c + 8) : 0U;
    }
  } else {
    const float* q0 = static_cast<const float*>(q) +
                      (static_cast<std::int64_t>(head) * q_rows + (r0 < q_rows ? r0 : 0)) * kF16D;
    const float* q1 = static_cast<const float*>(q) +
                      (static_cast<std::int64_t>(head) * q_rows + (r1 < q_rows ? r1 : 0)) * kF16D;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const int c = kk * 16 + tig * 2;
      const float2 v0a =
          r0 < q_rows ? *reinterpret_cast<const float2*>(q0 + c) : make_float2(0.0f, 0.0f);
      const float2 v1a =
          r1 < q_rows ? *reinterpret_cast<const float2*>(q1 + c) : make_float2(0.0f, 0.0f);
      const float2 v0b =
          r0 < q_rows ? *reinterpret_cast<const float2*>(q0 + c + 8) : make_float2(0.0f, 0.0f);
      const float2 v1b =
          r1 < q_rows ? *reinterpret_cast<const float2*>(q1 + c + 8) : make_float2(0.0f, 0.0f);
      qa[kk][0] = PackF16Pair(v0a.x, v0a.y);
      qa[kk][1] = PackF16Pair(v1a.x, v1a.y);
      qa[kk][2] = PackF16Pair(v0b.x, v0b.y);
      qa[kk][3] = PackF16Pair(v1b.x, v1b.y);
    }
  }

  const half* mask_row0 = mask + static_cast<std::int64_t>(r0 < q_rows ? r0 : 0) * padded_kv_cols;
  const half* mask_row1 = mask + static_cast<std::int64_t>(r1 < q_rows ? r1 : 0) * padded_kv_cols;
  const bool has_mask0 =
      (r0 < q_rows) && (*reinterpret_cast<const std::uint16_t*>(mask_row0) != 0x8000U);
  const bool has_mask1 =
      (r1 < q_rows) && (*reinterpret_cast<const std::uint16_t*>(mask_row1) != 0x8000U);

  float o[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  }
  float row_max[2] = {-INFINITY, -INFINITY};
  float row_sum[2] = {0.0f, 0.0f};

  const int lm_row = lane % 8;
  const int lm_mat = lane / 8;
  constexpr float kLog2e = 1.4426950408889634f;
  const float scale_log2 = scale * kLog2e;

  for (int tile = 0; tile < tiles; ++tile) {
    const int stage = tile % kStages;
    const int ahead = tile + kStages - 1;
    if (ahead < tiles) {
      load_tile(ahead, ahead % kStages);
    } else {
      CpAsyncCommitF16();
    }
    CpAsyncWaitF16<kStages - 1>();
    __syncthreads();

    float s[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
    }
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int key = np * 16 + (lm_mat >> 1) * 8 + lm_row;
        const int chunk = kk * 2 + (lm_mat & 1);
        std::uint32_t b0, b1, b2, b3;
        LdMatrixX4F16(k_smem(stage) + SwizzleF16(key, chunk), b0, b1, b2, b3);
        MmaF16(s[np * 2], qa[kk], b0, b1);
        MmaF16(s[np * 2 + 1], qa[kk], b2, b3);
      }
    }
    if (!has_mask0 && !has_mask1) {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        s[n][0] *= scale_log2;
        s[n][1] *= scale_log2;
        s[n][2] *= scale_log2;
        s[n][3] *= scale_log2;
      }
      if (tile * kF16Bc + kF16Bc > kv_rows) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int key = tile * kF16Bc + n * 8 + tig * 2;
          if (key >= kv_rows) {
            s[n][0] = s[n][2] = -INFINITY;
          }
          if (key + 1 >= kv_rows) {
            s[n][1] = s[n][3] = -INFINITY;
          }
        }
      }
    } else {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int key = tile * kF16Bc + n * 8 + tig * 2;
        const float2 m0_f2 = has_mask0
                                 ? __half22float2(*reinterpret_cast<const half2*>(mask_row0 + key))
                                 : make_float2(0.0f, 0.0f);
        const float2 m1_f2 = has_mask1
                                 ? __half22float2(*reinterpret_cast<const half2*>(mask_row1 + key))
                                 : make_float2(0.0f, 0.0f);
        s[n][0] = (s[n][0] * scale + m0_f2.x) * kLog2e;
        s[n][1] = (s[n][1] * scale + m0_f2.y) * kLog2e;
        s[n][2] = (s[n][2] * scale + m1_f2.x) * kLog2e;
        s[n][3] = (s[n][3] * scale + m1_f2.y) * kLog2e;
        if (key >= kv_rows) {
          s[n][0] = s[n][2] = -INFINITY;
        }
        if (key + 1 >= kv_rows) {
          s[n][1] = s[n][3] = -INFINITY;
        }
      }
    }

    float tile_max[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      tile_max[0] = fmaxf(tile_max[0], fmaxf(s[n][0], s[n][1]));
      tile_max[1] = fmaxf(tile_max[1], fmaxf(s[n][2], s[n][3]));
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffU, tile_max[r], 1));
      tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffU, tile_max[r], 2));
    }
    float correction[2];
    float safe_max[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float next = fmaxf(row_max[r], tile_max[r]);
      safe_max[r] = (next == -INFINITY) ? 0.0f : next;
      correction[r] = exp2f(row_max[r] - safe_max[r]);
      row_max[r] = next;
    }
    float tile_sum[2] = {0.0f, 0.0f};
    std::uint32_t pa[4][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float p0 = exp2f(s[n][0] - safe_max[0]);
      const float p1 = exp2f(s[n][1] - safe_max[0]);
      const float p2 = exp2f(s[n][2] - safe_max[1]);
      const float p3 = exp2f(s[n][3] - safe_max[1]);
      tile_sum[0] += p0 + p1;
      tile_sum[1] += p2 + p3;
      const int j = n / 2;
      if (n % 2 == 0) {
        pa[j][0] = PackF16Pair(p0, p1);
        pa[j][1] = PackF16Pair(p2, p3);
      } else {
        pa[j][2] = PackF16Pair(p0, p1);
        pa[j][3] = PackF16Pair(p2, p3);
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      row_sum[r] = row_sum[r] * correction[r] + tile_sum[r];
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      o[n][0] *= correction[0];
      o[n][1] *= correction[0];
      o[n][2] *= correction[1];
      o[n][3] *= correction[1];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        const int key = j * 16 + (lm_mat & 1) * 8 + lm_row;
        const int chunk = np * 2 + (lm_mat >> 1);
        std::uint32_t b0, b1, b2, b3;
        LdMatrixX4TransF16(v_smem(stage) + SwizzleF16(key, chunk), b0, b1, b2, b3);
        MmaF16(o[np * 2], pa[j], b0, b1);
        MmaF16(o[np * 2 + 1], pa[j], b2, b3);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    row_sum[r] += __shfl_xor_sync(0xffffffffU, row_sum[r], 1);
    row_sum[r] += __shfl_xor_sync(0xffffffffU, row_sum[r], 2);
  }
  const float inv[2] = {row_sum[0] > 0.0f ? 1.0f / row_sum[0] : 0.0f,
                        row_sum[1] > 0.0f ? 1.0f / row_sum[1] : 0.0f};
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    const int c = n * 8 + tig * 2;
    if constexpr (kOutIsBf16) {
      auto* out_b = static_cast<nv_bfloat16*>(out);
      if (r0 < q_rows) {
        *reinterpret_cast<nv_bfloat162*>(
            out_b + (static_cast<std::int64_t>(r0) * heads + head) * kF16D + c) =
            __floats2bfloat162_rn(o[n][0] * inv[0], o[n][1] * inv[0]);
      }
      if (r1 < q_rows) {
        *reinterpret_cast<nv_bfloat162*>(
            out_b + (static_cast<std::int64_t>(r1) * heads + head) * kF16D + c) =
            __floats2bfloat162_rn(o[n][2] * inv[1], o[n][3] * inv[1]);
      }
    } else {
      auto* out_f = static_cast<float*>(out);
      if (r0 < q_rows) {
        *reinterpret_cast<float2*>(out_f + (static_cast<std::int64_t>(r0) * heads + head) * kF16D +
                                   c) = make_float2(o[n][0] * inv[0], o[n][1] * inv[0]);
      }
      if (r1 < q_rows) {
        *reinterpret_cast<float2*>(out_f + (static_cast<std::int64_t>(r1) * heads + head) * kF16D +
                                   c) = make_float2(o[n][2] * inv[1], o[n][3] * inv[1]);
      }
    }
  }
}

__device__ __forceinline__ void MmaBf16(float (&d)[4], const std::uint32_t (&a)[4],
                                        std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint32_t PackBf16Pair(float lo, float hi) {
  const nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&b2);
}

// A pair of the query norm's weight as F32: a BF16 one widened, an F32 one
// (an importer-widened scale, WeightRole::f32_read) read as stored.
__device__ __forceinline__ float2 WeightPair(const nv_bfloat16* w, int d) {
  return __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(w + d));
}
__device__ __forceinline__ float2 WeightPair(const float* w, int d) {
  return *reinterpret_cast<const float2*>(w + d);
}

template <typename WeightT>
__device__ __forceinline__ void NormRopeRowBf16(std::uint32_t (&a)[8], std::uint32_t (&b)[8],
                                                const WeightT* w, const float* freqs, int tig,
                                                float eps) {
  float2 va[8];
  float2 vb[8];
  float sum_sq = 0.0f;
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    va[kk] = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&a[kk]));
    vb[kk] = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&b[kk]));
    sum_sq += va[kk].x * va[kk].x + va[kk].y * va[kk].y + vb[kk].x * vb[kk].x + vb[kk].y * vb[kk].y;
  }
  sum_sq += __shfl_xor_sync(0xffffffffU, sum_sq, 1);
  sum_sq += __shfl_xor_sync(0xffffffffU, sum_sq, 2);
  const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int d = kk * 16 + tig * 2 + h * 8;
      const float2 v = (h == 0) ? va[kk] : vb[kk];
      const float2 wf = WeightPair(w, d);
      const float2 cs = *reinterpret_cast<const float2*>(freqs + d);
      const float n0 = v.x * inv_rms * wf.x;
      const float n1 = v.y * inv_rms * wf.y;
      const float o0 = n0 * cs.x - n1 * cs.y;
      const float o1 = n0 * cs.y + n1 * cs.x;
      const std::uint32_t packed = PackBf16Pair(o0, o1);
      if (h == 0) {
        a[kk] = packed;
      } else {
        b[kk] = packed;
      }
    }
  }
}

template <int kStages, bool kOutIsBf16 = false, bool kNormQ = false, typename WeightT = nv_bfloat16>
__global__ void __launch_bounds__(kF16Threads, 1)
    FlashForwardBf16RowMajorKernel(const nv_bfloat16* __restrict__ q,
                                   const nv_bfloat16* __restrict__ k,
                                   const nv_bfloat16* __restrict__ v, const half* __restrict__ mask,
                                   void* __restrict__ out, int q_rows, int kv_rows,
                                   int padded_kv_cols, int heads, int heads_k, float scale,
                                   const WeightT* __restrict__ q_weight,
                                   const float* __restrict__ freqs, float q_eps,
                                   std::int64_t mask_plane) {
  extern __shared__ __align__(128) unsigned char smem[];
  // Several images (blockIdx.z): each image's rows (q_rows of them) after
  // the last's, attending its own keys under its own mask plane.
  {
    const auto image = static_cast<std::int64_t>(blockIdx.z);
    const std::int64_t q_at = image * q_rows * heads * kF16D;
    const std::int64_t kv_at = image * kv_rows * heads_k * kF16D;
    q += q_at;
    k += kv_at;
    v += kv_at;
    mask += image * mask_plane;
    if (freqs != nullptr) freqs += image * q_rows * kF16D;
    if constexpr (kOutIsBf16) {
      out = static_cast<nv_bfloat16*>(out) + q_at;
    } else {
      out = static_cast<float*>(out) + q_at;
    }
  }
  const std::uint32_t base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
  const auto k_smem = [&](int stage) { return base + (stage * kF16TileBytes); };
  const auto v_smem = [&](int stage) { return base + ((kStages + stage) * kF16TileBytes); };
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int group_id = lane >> 2;
  const int tig = lane & 3;
  const int head = static_cast<int>(blockIdx.y);
  const int group = heads / heads_k;
  const int kv_head = head / group;
  const int m0 = static_cast<int>(blockIdx.x) * kF16Br + warp * 16;

  const std::int64_t kv_stride = static_cast<std::int64_t>(heads_k) * kF16D;
  const nv_bfloat16* kh = k + static_cast<std::int64_t>(kv_head) * kF16D;
  const nv_bfloat16* vh = v + static_cast<std::int64_t>(kv_head) * kF16D;
  const int tiles = (kv_rows + kF16Bc - 1) / kF16Bc;

  auto load_tile = [&](int tile, int stage) {
    const int key0 = tile * kF16Bc;
#pragma unroll
    for (int i = 0; i < kF16Bc * kF16Chunks / kF16Threads; ++i) {
      const int item = tid + i * kF16Threads;
      const int row = item / kF16Chunks;
      const int chunk = item % kF16Chunks;
      const int key = key0 + row;
      const bool valid = key < kv_rows;
      const std::int64_t at = static_cast<std::int64_t>(valid ? key : 0);
      CpAsync16F16(k_smem(stage) + SwizzleF16(row, chunk), kh + at * kv_stride + chunk * 8, valid);
      CpAsync16F16(v_smem(stage) + SwizzleF16(row, chunk), vh + at * kv_stride + chunk * 8, valid);
    }
    CpAsyncCommitF16();
  };

#pragma unroll
  for (int t = 0; t < kStages - 1; ++t) {
    if (t < tiles) {
      load_tile(t, t);
    } else {
      CpAsyncCommitF16();
    }
  }

  const int r0 = m0 + group_id;
  const int r1 = r0 + 8;
  const nv_bfloat16* q0 =
      q + (static_cast<std::int64_t>(r0 < q_rows ? r0 : 0) * heads + head) * kF16D;
  const nv_bfloat16* q1 =
      q + (static_cast<std::int64_t>(r1 < q_rows ? r1 : 0) * heads + head) * kF16D;
  std::uint32_t qa[8][4];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    const int c = kk * 16 + tig * 2;
    qa[kk][0] = r0 < q_rows ? *reinterpret_cast<const std::uint32_t*>(q0 + c) : 0U;
    qa[kk][1] = r1 < q_rows ? *reinterpret_cast<const std::uint32_t*>(q1 + c) : 0U;
    qa[kk][2] = r0 < q_rows ? *reinterpret_cast<const std::uint32_t*>(q0 + c + 8) : 0U;
    qa[kk][3] = r1 < q_rows ? *reinterpret_cast<const std::uint32_t*>(q1 + c + 8) : 0U;
  }
  if constexpr (kNormQ) {
    std::uint32_t a0[8], b0[8], a1[8], b1[8];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      a0[kk] = qa[kk][0];
      b0[kk] = qa[kk][2];
      a1[kk] = qa[kk][1];
      b1[kk] = qa[kk][3];
    }
    const float* f0 = freqs + static_cast<std::int64_t>(r0 < q_rows ? r0 : q_rows - 1) * kF16D;
    const float* f1 = freqs + static_cast<std::int64_t>(r1 < q_rows ? r1 : q_rows - 1) * kF16D;
    NormRopeRowBf16(a0, b0, q_weight, f0, tig, q_eps);
    NormRopeRowBf16(a1, b1, q_weight, f1, tig, q_eps);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      qa[kk][0] = a0[kk];
      qa[kk][2] = b0[kk];
      qa[kk][1] = a1[kk];
      qa[kk][3] = b1[kk];
    }
  }

  const half* mask_row0 = mask + static_cast<std::int64_t>(r0 < q_rows ? r0 : 0) * padded_kv_cols;
  const half* mask_row1 = mask + static_cast<std::int64_t>(r1 < q_rows ? r1 : 0) * padded_kv_cols;
  const bool has_mask0 =
      (r0 < q_rows) && (*reinterpret_cast<const std::uint16_t*>(mask_row0) != 0x8000U);
  const bool has_mask1 =
      (r1 < q_rows) && (*reinterpret_cast<const std::uint16_t*>(mask_row1) != 0x8000U);

  float o[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  }
  float row_max[2] = {-INFINITY, -INFINITY};
  float row_sum[2] = {0.0f, 0.0f};

  const int lm_row = lane % 8;
  const int lm_mat = lane / 8;
  constexpr float kLog2e = 1.4426950408889634f;
  const float scale_log2 = scale * kLog2e;
  const float inv_scale = 1.0f / scale;

  for (int tile = 0; tile < tiles; ++tile) {
    const int stage = tile % kStages;
    const int ahead = tile + kStages - 1;
    if (ahead < tiles) {
      load_tile(ahead, ahead % kStages);
    } else {
      CpAsyncCommitF16();
    }
    CpAsyncWaitF16<kStages - 1>();
    __syncthreads();

    float s[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
    }
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int key = np * 16 + (lm_mat >> 1) * 8 + lm_row;
        const int chunk = kk * 2 + (lm_mat & 1);
        std::uint32_t b0, b1, b2, b3;
        LdMatrixX4F16(k_smem(stage) + SwizzleF16(key, chunk), b0, b1, b2, b3);
        MmaBf16(s[np * 2], qa[kk], b0, b1);
        MmaBf16(s[np * 2 + 1], qa[kk], b2, b3);
      }
    }
    if (!has_mask0 && !has_mask1) {
      if (tile * kF16Bc + kF16Bc > kv_rows) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int key = tile * kF16Bc + n * 8 + tig * 2;
          if (key >= kv_rows) {
            s[n][0] = s[n][2] = -INFINITY;
          }
          if (key + 1 >= kv_rows) {
            s[n][1] = s[n][3] = -INFINITY;
          }
        }
      }
    } else {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int key = tile * kF16Bc + n * 8 + tig * 2;
        const float2 m0_f2 = has_mask0
                                 ? __half22float2(*reinterpret_cast<const half2*>(mask_row0 + key))
                                 : make_float2(0.0f, 0.0f);
        const float2 m1_f2 = has_mask1
                                 ? __half22float2(*reinterpret_cast<const half2*>(mask_row1 + key))
                                 : make_float2(0.0f, 0.0f);
        s[n][0] += m0_f2.x * inv_scale;
        s[n][1] += m0_f2.y * inv_scale;
        s[n][2] += m1_f2.x * inv_scale;
        s[n][3] += m1_f2.y * inv_scale;
        if (key >= kv_rows) {
          s[n][0] = s[n][2] = -INFINITY;
        }
        if (key + 1 >= kv_rows) {
          s[n][1] = s[n][3] = -INFINITY;
        }
      }
    }

    float tile_max[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      tile_max[0] = fmaxf(tile_max[0], fmaxf(s[n][0], s[n][1]));
      tile_max[1] = fmaxf(tile_max[1], fmaxf(s[n][2], s[n][3]));
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffU, tile_max[r], 1));
      tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffU, tile_max[r], 2));
    }
    float correction[2];
    float scaled_max[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float next = fmaxf(row_max[r], tile_max[r]);
      const float safe_next = (next == -INFINITY) ? 0.0f : next;
      correction[r] = exp2f((row_max[r] - safe_next) * scale_log2);
      row_max[r] = next;
      scaled_max[r] = safe_next * scale_log2;
    }
    float tile_sum[2] = {0.0f, 0.0f};
    std::uint32_t pa[4][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const float p0 = exp2f(s[n][0] * scale_log2 - scaled_max[0]);
      const float p1 = exp2f(s[n][1] * scale_log2 - scaled_max[0]);
      const float p2 = exp2f(s[n][2] * scale_log2 - scaled_max[1]);
      const float p3 = exp2f(s[n][3] * scale_log2 - scaled_max[1]);
      tile_sum[0] += p0 + p1;
      tile_sum[1] += p2 + p3;
      const int j = n / 2;
      if (n % 2 == 0) {
        pa[j][0] = PackBf16Pair(p0, p1);
        pa[j][1] = PackBf16Pair(p2, p3);
      } else {
        pa[j][2] = PackBf16Pair(p0, p1);
        pa[j][3] = PackBf16Pair(p2, p3);
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      row_sum[r] = row_sum[r] * correction[r] + tile_sum[r];
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      o[n][0] *= correction[0];
      o[n][1] *= correction[0];
      o[n][2] *= correction[1];
      o[n][3] *= correction[1];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        const int key = j * 16 + (lm_mat & 1) * 8 + lm_row;
        const int chunk = np * 2 + (lm_mat >> 1);
        std::uint32_t b0, b1, b2, b3;
        LdMatrixX4TransF16(v_smem(stage) + SwizzleF16(key, chunk), b0, b1, b2, b3);
        MmaBf16(o[np * 2], pa[j], b0, b1);
        MmaBf16(o[np * 2 + 1], pa[j], b2, b3);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    row_sum[r] += __shfl_xor_sync(0xffffffffU, row_sum[r], 1);
    row_sum[r] += __shfl_xor_sync(0xffffffffU, row_sum[r], 2);
  }
  const float inv[2] = {row_sum[0] > 0.0f ? 1.0f / row_sum[0] : 0.0f,
                        row_sum[1] > 0.0f ? 1.0f / row_sum[1] : 0.0f};
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    const int c = n * 8 + tig * 2;
    if constexpr (kOutIsBf16) {
      auto* out_b = static_cast<nv_bfloat16*>(out);
      if (r0 < q_rows) {
        *reinterpret_cast<nv_bfloat162*>(
            out_b + (static_cast<std::int64_t>(r0) * heads + head) * kF16D + c) =
            __floats2bfloat162_rn(o[n][0] * inv[0], o[n][1] * inv[0]);
      }
      if (r1 < q_rows) {
        *reinterpret_cast<nv_bfloat162*>(
            out_b + (static_cast<std::int64_t>(r1) * heads + head) * kF16D + c) =
            __floats2bfloat162_rn(o[n][2] * inv[1], o[n][3] * inv[1]);
      }
    } else {
      auto* out_f = static_cast<float*>(out);
      if (r0 < q_rows) {
        *reinterpret_cast<float2*>(out_f + (static_cast<std::int64_t>(r0) * heads + head) * kF16D +
                                   c) = make_float2(o[n][0] * inv[0], o[n][1] * inv[0]);
      }
      if (r1 < q_rows) {
        *reinterpret_cast<float2*>(out_f + (static_cast<std::int64_t>(r1) * heads + head) * kF16D +
                                   c) = make_float2(o[n][2] * inv[1], o[n][3] * inv[1]);
      }
    }
  }
}
// llmp.image.attention_mask_pack: every packed row whole (the masked
// attention's PackAttentionMaskKernel marks a row, writing only its first
// element): -inf past the mask's columns and rows. With `mark` (a square
// mask: its columns are the attention's keys, so no key is padding), a row
// the mask leaves whole is -0 then zeros (the attention reads the -0 as "no
// mask"); otherwise the zeros alone. Each plane (blockIdx.y, `plane_pitch`
// floats apart in the source) its own.
__global__ void PackAttentionMaskWholeKernel(const float* __restrict__ src, half* __restrict__ dst,
                                             std::int64_t real_cols, std::int64_t real_rows,
                                             std::int64_t padded_cols, std::size_t pitch, bool mark,
                                             std::size_t plane_pitch) {
  const std::int64_t row = blockIdx.x;
  const auto plane = static_cast<std::int64_t>(blockIdx.y);
  src += static_cast<std::size_t>(plane) * plane_pitch;
  dst += plane * padded_cols * static_cast<std::int64_t>(gridDim.x);
  half* row_dst = dst + padded_cols * row;
  if (row >= real_rows) {
    for (std::int64_t col = threadIdx.x; col < padded_cols; col += 256)
      row_dst[col] = __float2half(-INFINITY);
    return;
  }
  const float* row_src = src + static_cast<std::size_t>(row) * pitch;
  int any_nonzero = 0;
  for (std::int64_t col = threadIdx.x; col < real_cols; col += 256) {
    if (row_src[col] != 0.0f) {
      any_nonzero = 1;
      break;
    }
  }
  const bool whole = __syncthreads_or(any_nonzero) == 0 && mark;
  for (std::int64_t col = threadIdx.x; col < padded_cols; col += 256) {
    half val = __float2half(-INFINITY);
    if (col < real_cols) {
      const float f = row_src[col];
      val = (f == 0.0f) ? __ushort_as_half(whole && col == 0 ? 0x8000U : 0x0000U) : __float2half(f);
    }
    row_dst[col] = val;
  }
}
}  // namespace

std::expected<void, KernelFailure> RunAttentionMaskPack(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckAttentionMaskPack(node); !checked) return checked;
  const ggml_tensor* mask = node->src[0];
  return launch.Run(base::Bytes(0), [node, mask](ggml_backend_cuda_context& context) {
    const dim3 grid(static_cast<unsigned>(node->ne[1]), static_cast<unsigned>(node->ne[3]));
    PackAttentionMaskWholeKernel<<<grid, 256, 0, context.stream()>>>(
        static_cast<const float*>(mask->data), static_cast<half*>(node->data), mask->ne[0],
        mask->ne[1], node->ne[0], mask->nb[1] / sizeof(float), mask->ne[0] == mask->ne[1],
        mask->nb[3] / sizeof(float));
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunQkAttention(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckQkAttention(node); !checked) return checked;
  static PerDeviceOnce raised;
  const bool ready = raised.Ensure(launch.device(), [] {
    const int smem = SmemForF16(kF16Depth);
    if (cudaFuncSetAttribute(FlashForwardBf16RowMajorKernel<kF16Depth, false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
        cudaFuncSetAttribute(FlashForwardBf16RowMajorKernel<kF16Depth, true, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
        cudaFuncSetAttribute(FlashForwardBf16RowMajorKernel<kF16Depth, false, true, float>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
        cudaFuncSetAttribute(FlashForwardBf16RowMajorKernel<kF16Depth, true, true, float>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess)
      return true;
    (void)cudaGetLastError();
    return false;
  });
  if (!ready) return detail::Rejected("attention shared memory limit");
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* k = node->src[2];
    // Several images (CheckQkAttention): the mask's planes, each image's
    // rows the query's rows over them.
    const ggml_tensor* packed = node->src[4];
    const auto images = static_cast<int>(packed->ne[3]);
    const int rows = static_cast<int>(q->ne[1] / images);
    const int heads = static_cast<int>(q->ne[0] / kF16D);
    const int heads_k = static_cast<int>(k->ne[0] / kF16D);
    const dim3 grid(static_cast<unsigned>((rows + kF16Br - 1) / kF16Br),
                    static_cast<unsigned>(heads), static_cast<unsigned>(images));
    const auto plane = static_cast<std::int64_t>(packed->nb[3] / sizeof(half));
    const auto smem = static_cast<std::size_t>(SmemForF16(kF16Depth));
    const auto* qb = static_cast<const nv_bfloat16*>(q->data);
    const auto* kb = static_cast<const nv_bfloat16*>(k->data);
    const auto* vb = static_cast<const nv_bfloat16*>(node->src[3]->data);
    const auto* mask = static_cast<const half*>(node->src[4]->data);
    const auto* table = static_cast<const float*>(node->src[5]->data);
    const int cells = static_cast<int>(node->src[4]->ne[0]);
    const float eps = LlmpOpFloat(node, 0);
    const float scale = LlmpOpFloat(node, 1);
    // The query norm's weight as stored: BF16, or F32 (an importer-widened
    // scale, read without a per-step convert).
    const auto launch_with = [&]<typename WeightT>(const WeightT* wq) {
      if (node->type == GGML_TYPE_BF16) {
        FlashForwardBf16RowMajorKernel<kF16Depth, true, true, WeightT>
            <<<grid, kF16Threads, smem, context.stream()>>>(qb, kb, vb, mask, node->data, rows,
                                                            rows, cells, heads, heads_k, scale, wq,
                                                            table, eps, plane);
      } else {
        FlashForwardBf16RowMajorKernel<kF16Depth, false, true, WeightT>
            <<<grid, kF16Threads, smem, context.stream()>>>(qb, kb, vb, mask, node->data, rows,
                                                            rows, cells, heads, heads_k, scale, wq,
                                                            table, eps, plane);
      }
    };
    if (node->src[1]->type == GGML_TYPE_F32)
      launch_with(static_cast<const float*>(node->src[1]->data));
    else
      launch_with(static_cast<const nv_bfloat16*>(node->src[1]->data));
    CUDA_CHECK(cudaGetLastError());
  });
}
std::expected<std::uint64_t, KernelFailure> PlanAttentionF32(const LaunchContext& launch,
                                                             const ggml_tensor* node) {
  auto plan = CheckAttentionF32(node);
  if (!plan) return std::unexpected(plan.error());
  auto output = *node;
  auto query = *node->src[0];
  output.data = reinterpret_cast<void*>(0x100000000ULL);
  output.view_src = nullptr;
  output.view_offs = 0;
  query.data = reinterpret_cast<void*>(0x200000000ULL);
  query.view_src = nullptr;
  query.view_offs = 0;
  output.src[0] = &query;
  auto flash = Physical(launch, &output, *plan, reinterpret_cast<std::byte*>(0x1000000000ULL));
  if (!flash) return std::unexpected(flash.error());
  static PerDeviceOnce raised;
  const bool ready = raised.Ensure(launch.device(), [] {
    const int smem = SmemForF16(kF16Depth);
    if (cudaFuncSetAttribute(FlashForwardF16Kernel<kF16Depth, false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
        cudaFuncSetAttribute(FlashForwardF16Kernel<kF16Depth, true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
        cudaFuncSetAttribute(FlashForwardF16Kernel<kF16Depth, false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
        cudaFuncSetAttribute(FlashForwardF16Kernel<kF16Depth, true, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
        cudaFuncSetAttribute(FlashForwardBf16RowMajorKernel<kF16Depth, false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
        cudaFuncSetAttribute(FlashForwardBf16RowMajorKernel<kF16Depth, true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
        cudaFuncSetAttribute(FlashForwardBf16RowMajorKernel<kF16Depth, false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
        cudaFuncSetAttribute(FlashForwardBf16RowMajorKernel<kF16Depth, true, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
        cudaFuncSetAttribute(FlashForwardBf16RowMajorKernel<kF16Depth, false, true, float>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
        cudaFuncSetAttribute(FlashForwardBf16RowMajorKernel<kF16Depth, true, true, float>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess) {
      return true;
    }
    (void)cudaGetLastError();
    return false;
  });
  if (!ready) {
    return detail::Rejected("attention shared memory limit");
  }
  return plan->packing_bytes + flash->scratch;
}
std::expected<void, KernelFailure> AttentionF32(LaunchContext& launch, ggml_tensor* node) {
  auto plan = CheckAttentionF32(node);
  if (!plan) return std::unexpected(plan.error());
  const auto workspace = launch.workspace();
  auto* scratch = reinterpret_cast<std::byte*>(workspace.base);
  auto flash = Physical(launch, node, *plan, scratch);
  if (!flash) return std::unexpected(flash.error());
  const auto bytes = plan->packing_bytes + flash->scratch;
  if (bytes > workspace.size.value()) return detail::Rejected("attention exceeds lent scratch");
  if (auto clear = CheckClearOf(node, workspace.base, bytes); !clear) return clear;
  const auto run = detail::FlashAttnMmaCase128(flash->columns);
  if (run == nullptr) return detail::Rejected("attention has no compiled query tile");
  const float scale = detail::ParamF32(node, 0);
  return launch.Run(base::Bytes(bytes), [&](ggml_backend_cuda_context& context) {
    ggml_cuda_pool_alloc<std::byte> memory(context.pool(), plan->packing_bytes);
    base::Check(reinterpret_cast<std::uintptr_t>(memory.get()) == workspace.base,
                "attention packing starts at the paid pool base");
    PackedAttention packed;
    Make(packed, node, *plan, memory.get());
    cudaStream_t stream = context.stream();
    LaunchPackAttentionKv(stream, node->src[1], packed.padded[0], false);
    CUDA_CHECK(cudaGetLastError());
    if (internal::CudaErrorPending()) return;
    LaunchPackAttentionKv(stream, node->src[2], packed.padded[1], false);
    CUDA_CHECK(cudaGetLastError());
    if (internal::CudaErrorPending()) return;
    LaunchPackAttentionMask(stream, node->src[3], packed.padded[2]);
    CUDA_CHECK(cudaGetLastError());
    if (internal::CudaErrorPending()) return;
    const int q_rows = static_cast<int>(node->src[0]->ne[1]);
    const int kv_rows = static_cast<int>(node->src[1]->ne[1]);
    const int padded_kv_cols = static_cast<int>(plan->cells);
    const int heads = static_cast<int>(node->src[0]->ne[2]);
    const dim3 grid(static_cast<unsigned>((q_rows + kF16Br - 1) / kF16Br),
                    static_cast<unsigned>(heads));
    const auto smem = static_cast<std::size_t>(SmemForF16(kF16Depth));
    const auto* m_ptr = reinterpret_cast<const half*>(packed.padded[2].data);
    const auto* k_ptr = reinterpret_cast<const half*>(packed.padded[0].data);
    const auto* v_ptr = reinterpret_cast<const half*>(packed.padded[1].data);
    FlashForwardF16Kernel<kF16Depth, false, false>
        <<<grid, kF16Threads, smem, stream>>>(node->src[0]->data, k_ptr, v_ptr, m_ptr, node->data,
                                              q_rows, kv_rows, padded_kv_cols, heads, scale);
    CUDA_CHECK(cudaGetLastError());
  });
}

namespace {
constexpr int kD64 = 64;
constexpr int kD64Br = 16;
constexpr int kD64Bc = 16;
constexpr int kD64Threads = 128;  // 4 warps; 8 threads per query row (8 elems each)

__device__ __forceinline__ float LoadF32Strided(const char* base, int d, int kv, std::size_t nb0,
                                                std::size_t nb1) {
  return *reinterpret_cast<const float*>(base + static_cast<std::size_t>(d) * nb0 +
                                         static_cast<std::size_t>(kv) * nb1);
}

// Exact-F32 online-softmax FlashAttention for D=64, nq > 1 (bidirectional or
// masked, MHA or GQA, contiguous or strided K/V). Zero workspace, static 8 KB
// shared memory, CUDA-graph capturable.
__global__ void FlashForwardF32D64Kernel(
    const float* __restrict__ q_all, const char* __restrict__ k_all, const char* __restrict__ v_all,
    const char* __restrict__ mask_all, float* __restrict__ dst_all, int nq, int nk, int heads,
    int kv_heads, float scale, std::size_t k_nb0, std::size_t k_nb1, std::size_t k_nb2,
    std::size_t v_nb0, std::size_t v_nb1, std::size_t v_nb2, std::size_t m_nb0, std::size_t m_nb1,
    bool k_vec4, bool v_vec4) {
  __shared__ float s_k[kD64Bc][kD64];
  __shared__ float s_v[kD64Bc][kD64];

  const int head = static_cast<int>(blockIdx.y);
  const int kv_head = head / (heads / kv_heads);
  const int q_block = static_cast<int>(blockIdx.x) * kD64Br;
  const int tid = static_cast<int>(threadIdx.x);
  const int q_local = tid >> 3;  // 0..15
  const int lane8 = tid & 7;     // 0..7
  const int d_base = lane8 * 8;  // 0, 8, ..., 56
  const int q_row = q_block + q_local;
  const bool valid_q = q_row < nq;

  float q_reg[8];
  float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (valid_q) {
    const float* q_ptr = q_all +
                         (static_cast<std::size_t>(head) * static_cast<std::size_t>(nq) +
                          static_cast<std::size_t>(q_row)) *
                             kD64 +
                         d_base;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4);
    q_reg[0] = q0.x * scale;
    q_reg[1] = q0.y * scale;
    q_reg[2] = q0.z * scale;
    q_reg[3] = q0.w * scale;
    q_reg[4] = q1.x * scale;
    q_reg[5] = q1.y * scale;
    q_reg[6] = q1.z * scale;
    q_reg[7] = q1.w * scale;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) q_reg[i] = 0.0f;
  }

  float m_val = -INFINITY;
  float l_val = 0.0f;

  const char* k_head = k_all + static_cast<std::size_t>(kv_head) * k_nb2;
  const char* v_head = v_all + static_cast<std::size_t>(kv_head) * v_nb2;
  const char* m_row =
      (mask_all && valid_q) ? (mask_all + static_cast<std::size_t>(q_row) * m_nb1) : nullptr;

  const int load_kv = tid >> 3;      // 0..15 (row in Bc)
  const int load_d = (tid & 7) * 8;  // 0, 8, ..., 56

  for (int kv_base = 0; kv_base < nk; kv_base += kD64Bc) {
    const int kv_idx = kv_base + load_kv;
    if (kv_idx < nk) {
      if (k_vec4) {
        const float* kp =
            reinterpret_cast<const float*>(k_head + static_cast<std::size_t>(kv_idx) * k_nb1) +
            load_d;
        *reinterpret_cast<float4*>(&s_k[load_kv][load_d]) = *reinterpret_cast<const float4*>(kp);
        *reinterpret_cast<float4*>(&s_k[load_kv][load_d + 4]) =
            *reinterpret_cast<const float4*>(kp + 4);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          s_k[load_kv][load_d + i] = LoadF32Strided(k_head, load_d + i, kv_idx, k_nb0, k_nb1);
      }
      if (v_vec4) {
        const float* vp =
            reinterpret_cast<const float*>(v_head + static_cast<std::size_t>(kv_idx) * v_nb1) +
            load_d;
        *reinterpret_cast<float4*>(&s_v[load_kv][load_d]) = *reinterpret_cast<const float4*>(vp);
        *reinterpret_cast<float4*>(&s_v[load_kv][load_d + 4]) =
            *reinterpret_cast<const float4*>(vp + 4);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          s_v[load_kv][load_d + i] = LoadF32Strided(v_head, load_d + i, kv_idx, v_nb0, v_nb1);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s_k[load_kv][load_d + i] = 0.0f;
        s_v[load_kv][load_d + i] = 0.0f;
      }
    }
    __syncthreads();

    const int tile_len = min(kD64Bc, nk - kv_base);
    float scores[kD64Bc];
    float tile_max = -INFINITY;
    for (int j = 0; j < tile_len; ++j) {
      const float4 k0 = *reinterpret_cast<const float4*>(&s_k[j][d_base]);
      const float4 k1 = *reinterpret_cast<const float4*>(&s_k[j][d_base + 4]);
      float dot = fmaf(q_reg[0], k0.x, 0.0f);
      dot = fmaf(q_reg[1], k0.y, dot);
      dot = fmaf(q_reg[2], k0.z, dot);
      dot = fmaf(q_reg[3], k0.w, dot);
      dot = fmaf(q_reg[4], k1.x, dot);
      dot = fmaf(q_reg[5], k1.y, dot);
      dot = fmaf(q_reg[6], k1.z, dot);
      dot = fmaf(q_reg[7], k1.w, dot);
      dot += __shfl_xor_sync(0xffffffffU, dot, 4, 8);
      dot += __shfl_xor_sync(0xffffffffU, dot, 2, 8);
      dot += __shfl_xor_sync(0xffffffffU, dot, 1, 8);
      if (m_row) {
        dot +=
            *reinterpret_cast<const float*>(m_row + static_cast<std::size_t>(kv_base + j) * m_nb0);
      }
      scores[j] = dot;
      tile_max = fmaxf(tile_max, dot);
    }

    const float m_new = fmaxf(m_val, tile_max);
    const float alpha = (m_val == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_val - m_new);
    l_val *= alpha;
#pragma unroll
    for (int i = 0; i < 8; ++i) o_reg[i] *= alpha;

    for (int j = 0; j < tile_len; ++j) {
      const float p = (m_new == -INFINITY) ? 0.0f : expf(scores[j] - m_new);
      l_val += p;
      const float4 v0 = *reinterpret_cast<const float4*>(&s_v[j][d_base]);
      const float4 v1 = *reinterpret_cast<const float4*>(&s_v[j][d_base + 4]);
      o_reg[0] = fmaf(p, v0.x, o_reg[0]);
      o_reg[1] = fmaf(p, v0.y, o_reg[1]);
      o_reg[2] = fmaf(p, v0.z, o_reg[2]);
      o_reg[3] = fmaf(p, v0.w, o_reg[3]);
      o_reg[4] = fmaf(p, v1.x, o_reg[4]);
      o_reg[5] = fmaf(p, v1.y, o_reg[5]);
      o_reg[6] = fmaf(p, v1.z, o_reg[6]);
      o_reg[7] = fmaf(p, v1.w, o_reg[7]);
    }
    m_val = m_new;
    __syncthreads();
  }

  if (valid_q) {
    const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
    float* out_ptr = dst_all +
                     (static_cast<std::size_t>(q_row) * static_cast<std::size_t>(heads) +
                      static_cast<std::size_t>(head)) *
                         kD64 +
                     d_base;
    float4 o0{o_reg[0] * inv_l, o_reg[1] * inv_l, o_reg[2] * inv_l, o_reg[3] * inv_l};
    float4 o1{o_reg[4] * inv_l, o_reg[5] * inv_l, o_reg[6] * inv_l, o_reg[7] * inv_l};
    *reinterpret_cast<float4*>(out_ptr) = o0;
    *reinterpret_cast<float4*>(out_ptr + 4) = o1;
  }
}

// Exact-F32 single-query decode attention for D=64 (nq == 1).
// 8 warps per head split nk; each warp's 32 lanes hold d0=lane, d1=lane+32.
__global__ void FlashDecodeF32D64Kernel(
    const float* __restrict__ q_all, const char* __restrict__ k_all, const char* __restrict__ v_all,
    const char* __restrict__ mask_all, float* __restrict__ dst_all, int nk, int heads, int kv_heads,
    float scale, std::size_t k_nb0, std::size_t k_nb1, std::size_t k_nb2, std::size_t v_nb0,
    std::size_t v_nb1, std::size_t v_nb2, std::size_t m_nb0) {
  constexpr int kWarps = 8;
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_o[kWarps][kD64];

  const int head = static_cast<int>(blockIdx.x);
  const int kv_head = head / (heads / kv_heads);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int d0 = lane;
  const int d1 = lane + 32;

  const float* q_ptr = q_all + static_cast<std::size_t>(head) * kD64;
  const float q0 = q_ptr[d0] * scale;
  const float q1 = q_ptr[d1] * scale;

  const char* k_head = k_all + static_cast<std::size_t>(kv_head) * k_nb2;
  const char* v_head = v_all + static_cast<std::size_t>(kv_head) * v_nb2;

  float m_w = -INFINITY;
  float l_w = 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;

  for (int kv = warp; kv < nk; kv += kWarps) {
    float mask_val = 0.0f;
    if (mask_all) {
      mask_val = *reinterpret_cast<const float*>(mask_all + static_cast<std::size_t>(kv) * m_nb0);
      if (mask_val == -INFINITY) continue;
    }
    const float k0 = LoadF32Strided(k_head, d0, kv, k_nb0, k_nb1);
    const float k1 = LoadF32Strided(k_head, d1, kv, k_nb0, k_nb1);
    float dot = fmaf(q0, k0, q1 * k1);
    dot += __shfl_xor_sync(0xffffffffU, dot, 16);
    dot += __shfl_xor_sync(0xffffffffU, dot, 8);
    dot += __shfl_xor_sync(0xffffffffU, dot, 4);
    dot += __shfl_xor_sync(0xffffffffU, dot, 2);
    dot += __shfl_xor_sync(0xffffffffU, dot, 1);
    dot += mask_val;
    const float m_new = fmaxf(m_w, dot);
    const float alpha = (m_w == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_w - m_new);
    const float p = (m_new == -INFINITY) ? 0.0f : expf(dot - m_new);
    const float v0 = LoadF32Strided(v_head, d0, kv, v_nb0, v_nb1);
    const float v1 = LoadF32Strided(v_head, d1, kv, v_nb0, v_nb1);
    l_w = l_w * alpha + p;
    o0 = fmaf(o0, alpha, p * v0);
    o1 = fmaf(o1, alpha, p * v1);
    m_w = m_new;
  }

  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
  s_o[warp][d0] = o0;
  s_o[warp][d1] = o1;
  __syncthreads();

  if (warp == 0) {
    float m_tot = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) m_tot = fmaxf(m_tot, s_m[w]);
    float l_tot = 0.0f;
    float out0 = 0.0f;
    float out1 = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float scale_w =
          (s_m[w] == -INFINITY || m_tot == -INFINITY) ? 0.0f : expf(s_m[w] - m_tot);
      l_tot += s_l[w] * scale_w;
      out0 = fmaf(s_o[w][d0], scale_w, out0);
      out1 = fmaf(s_o[w][d1], scale_w, out1);
    }
    const float inv_l = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
    float* out_ptr = dst_all + static_cast<std::size_t>(head) * kD64;
    out_ptr[d0] = out0 * inv_l;
    out_ptr[d1] = out1 * inv_l;
  }
}
// Exact-F32 2D-register-blocked online-softmax FlashAttention for D=64, nq > 1.
// Br=32, Bc=32, 256 threads (16x16): each thread owns 2 query rows x 2 keys in
// Q@K^T (zero warp shuffles) and 2 query rows x 4 dims in P@V (in-register
// rescale, zero s_tmp roundtrips). 29 KB static smem, 0 workspace, 100% exact FP32.
__global__ void FlashForwardF32D64ExactKernel(
    const float* __restrict__ q_all, const char* __restrict__ k_all, const char* __restrict__ v_all,
    const char* __restrict__ mask_all, float* __restrict__ dst_all, int nq, int nk, int heads,
    int kv_heads, float scale, std::size_t k_nb0, std::size_t k_nb1, std::size_t k_nb2,
    std::size_t v_nb0, std::size_t v_nb1, std::size_t v_nb2, std::size_t m_nb0, std::size_t m_nb1,
    bool k_vec4, bool v_vec4, bool v_transposed) {
  constexpr int kBr = 32;
  constexpr int kBc = 32;
  constexpr int kStride = kD64 + 1;  // 65: bank-conflict-free
  constexpr int kPStride = kBc + 1;  // 33: bank-conflict-free

  __shared__ float s_q[kBr][kStride];   // 8.3 KB
  __shared__ float s_k[kBc][kStride];   // 8.3 KB
  __shared__ float s_v[kBc][kStride];   // 8.3 KB
  __shared__ float s_p[kBr][kPStride];  // 4.2 KB
  __shared__ float s_m[kBr];
  __shared__ float s_l[kBr];
  __shared__ float s_alpha[kBr];

  const int head = static_cast<int>(blockIdx.y);
  const int kv_head = head / (heads / kv_heads);
  const int q_block = static_cast<int>(blockIdx.x) * kBr;
  const int tid = static_cast<int>(threadIdx.x);
  const int ty = tid >> 4;    // 0..15 (2 query rows each)
  const int tx = tid & 15;    // 0..15 (2 keys or 4 dims each)
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;  // 0..31

  if (tid < kBr) {
    s_m[tid] = -INFINITY;
    s_l[tid] = 0.0f;
  }

  // Load Q tile [32, 64] into s_q (256 threads x 8 floats = 2048 floats).
  {
    const int r = tid >> 3;        // 0..31
    const int c8 = (tid & 7) * 8;  // 0, 8, ..., 56
    const int q_row = q_block + r;
    if (q_row < nq) {
      const float* qp = q_all +
                        (static_cast<std::size_t>(head) * static_cast<std::size_t>(nq) +
                         static_cast<std::size_t>(q_row)) *
                            kD64 +
                        c8;
      const float4 q0 = *reinterpret_cast<const float4*>(qp);
      const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
      s_q[r][c8 + 0] = q0.x * scale;
      s_q[r][c8 + 1] = q0.y * scale;
      s_q[r][c8 + 2] = q0.z * scale;
      s_q[r][c8 + 3] = q0.w * scale;
      s_q[r][c8 + 4] = q1.x * scale;
      s_q[r][c8 + 5] = q1.y * scale;
      s_q[r][c8 + 6] = q1.z * scale;
      s_q[r][c8 + 7] = q1.w * scale;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) s_q[r][c8 + i] = 0.0f;
    }
  }

  float o00 = 0.0f, o01 = 0.0f, o02 = 0.0f, o03 = 0.0f;
  float o10 = 0.0f, o11 = 0.0f, o12 = 0.0f, o13 = 0.0f;

  const char* k_head = k_all + static_cast<std::size_t>(kv_head) * k_nb2;
  const char* v_head = v_all + static_cast<std::size_t>(kv_head) * v_nb2;

  const int r0 = ty * 2;
  const int r1 = r0 + 1;
  const int c0 = tx * 2;
  const int c1 = c0 + 1;
  const int d_base = tx * 4;

  const int ld_r = tid >> 3;        // 0..31
  const int ld_c8 = (tid & 7) * 8;  // 0..56

  __syncthreads();

  for (int kv_base = 0; kv_base < nk; kv_base += kBc) {
    const int tile_len = min(kBc, nk - kv_base);

    // 1. Load K tile [32, 64] and V tile [32, 64] cooperatively.
    if (ld_r < tile_len) {
      if (k_vec4) {
        const float* kp = reinterpret_cast<const float*>(
                              k_head + static_cast<std::size_t>(kv_base + ld_r) * k_nb1) +
                          ld_c8;
        const float4 k0 = *reinterpret_cast<const float4*>(kp);
        const float4 k1 = *reinterpret_cast<const float4*>(kp + 4);
        s_k[ld_r][ld_c8 + 0] = k0.x;
        s_k[ld_r][ld_c8 + 1] = k0.y;
        s_k[ld_r][ld_c8 + 2] = k0.z;
        s_k[ld_r][ld_c8 + 3] = k0.w;
        s_k[ld_r][ld_c8 + 4] = k1.x;
        s_k[ld_r][ld_c8 + 5] = k1.y;
        s_k[ld_r][ld_c8 + 6] = k1.z;
        s_k[ld_r][ld_c8 + 7] = k1.w;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          s_k[ld_r][ld_c8 + i] = LoadF32Strided(k_head, ld_c8 + i, kv_base + ld_r, k_nb0, k_nb1);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) s_k[ld_r][ld_c8 + i] = 0.0f;
    }
    if (v_vec4) {
      if (ld_r < tile_len) {
        const float* vp = reinterpret_cast<const float*>(
                              v_head + static_cast<std::size_t>(kv_base + ld_r) * v_nb1) +
                          ld_c8;
        const float4 v0 = *reinterpret_cast<const float4*>(vp);
        const float4 v1 = *reinterpret_cast<const float4*>(vp + 4);
        s_v[ld_r][ld_c8 + 0] = v0.x;
        s_v[ld_r][ld_c8 + 1] = v0.y;
        s_v[ld_r][ld_c8 + 2] = v0.z;
        s_v[ld_r][ld_c8 + 3] = v0.w;
        s_v[ld_r][ld_c8 + 4] = v1.x;
        s_v[ld_r][ld_c8 + 5] = v1.y;
        s_v[ld_r][ld_c8 + 6] = v1.z;
        s_v[ld_r][ld_c8 + 7] = v1.w;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) s_v[ld_r][ld_c8 + i] = 0.0f;
      }
    } else if (v_transposed) {
      // 8 warps x 32 lanes: each warp loads 8 dims x 32 contiguous kv -> 100% coalesced!
      for (int d = warp; d < kD64; d += 8) {
        const float* vp =
            reinterpret_cast<const float*>(v_head + static_cast<std::size_t>(d) * v_nb0) + kv_base;
        s_v[lane][d] = (lane < tile_len) ? vp[lane] : 0.0f;
      }
    } else if (ld_r < tile_len) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        s_v[ld_r][ld_c8 + i] = LoadF32Strided(v_head, ld_c8 + i, kv_base + ld_r, v_nb0, v_nb1);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) s_v[ld_r][ld_c8 + i] = 0.0f;
    }
    __syncthreads();

    // 2. Compute S = Q @ K^T: 2x2 scores per thread, zero warp shuffles!
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
#pragma unroll 8
    for (int k = 0; k < kD64; ++k) {
      const float q0 = s_q[r0][k];
      const float q1 = s_q[r1][k];
      const float k0 = s_k[c0][k];
      const float k1 = s_k[c1][k];
      s00 = fmaf(q0, k0, s00);
      s01 = fmaf(q0, k1, s01);
      s10 = fmaf(q1, k0, s10);
      s11 = fmaf(q1, k1, s11);
    }
    if (mask_all) {
      const int qr0 = q_block + r0;
      const int qr1 = q_block + r1;
      if (qr0 < nq) {
        if (c0 < tile_len)
          s00 += *reinterpret_cast<const float*>(mask_all + static_cast<std::size_t>(qr0) * m_nb1 +
                                                 static_cast<std::size_t>(kv_base + c0) * m_nb0);
        if (c1 < tile_len)
          s01 += *reinterpret_cast<const float*>(mask_all + static_cast<std::size_t>(qr0) * m_nb1 +
                                                 static_cast<std::size_t>(kv_base + c1) * m_nb0);
      }
      if (qr1 < nq) {
        if (c0 < tile_len)
          s10 += *reinterpret_cast<const float*>(mask_all + static_cast<std::size_t>(qr1) * m_nb1 +
                                                 static_cast<std::size_t>(kv_base + c0) * m_nb0);
        if (c1 < tile_len)
          s11 += *reinterpret_cast<const float*>(mask_all + static_cast<std::size_t>(qr1) * m_nb1 +
                                                 static_cast<std::size_t>(kv_base + c1) * m_nb0);
      }
    }
    s_p[r0][c0] = s00;
    s_p[r0][c1] = s01;
    s_p[r1][c0] = s10;
    s_p[r1][c1] = s11;
    __syncthreads();

    // 3. Online softmax: 8 warps handle 32 rows (4 rows per warp, 32 lanes = 32 cols).
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int r = warp * 4 + step;
      const float val = (lane < tile_len) ? s_p[r][lane] : -INFINITY;
      float row_max = val;
      row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffU, row_max, 16));
      row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffU, row_max, 8));
      row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffU, row_max, 4));
      row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffU, row_max, 2));
      row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffU, row_max, 1));

      const float m_old = s_m[r];
      const float m_new = fmaxf(m_old, row_max);
      const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);
      const float p = (lane < tile_len && m_new != -INFINITY) ? expf(val - m_new) : 0.0f;

      float row_sum = p;
      row_sum += __shfl_xor_sync(0xffffffffU, row_sum, 16);
      row_sum += __shfl_xor_sync(0xffffffffU, row_sum, 8);
      row_sum += __shfl_xor_sync(0xffffffffU, row_sum, 4);
      row_sum += __shfl_xor_sync(0xffffffffU, row_sum, 2);
      row_sum += __shfl_xor_sync(0xffffffffU, row_sum, 1);

      s_p[r][lane] = p;
      if (lane == 0) {
        s_m[r] = m_new;
        s_l[r] = s_l[r] * alpha + row_sum;
        s_alpha[r] = alpha;
      }
    }
    __syncthreads();

    // 4. Rescale O in registers + accumulate O += P @ V (2 rows x 4 dims per thread).
    const float a0 = s_alpha[r0];
    const float a1 = s_alpha[r1];
    o00 *= a0;
    o01 *= a0;
    o02 *= a0;
    o03 *= a0;
    o10 *= a1;
    o11 *= a1;
    o12 *= a1;
    o13 *= a1;
#pragma unroll 8
    for (int j = 0; j < tile_len; ++j) {
      const float p0 = s_p[r0][j];
      const float p1 = s_p[r1][j];
      const float v0 = s_v[j][d_base + 0];
      const float v1 = s_v[j][d_base + 1];
      const float v2 = s_v[j][d_base + 2];
      const float v3 = s_v[j][d_base + 3];
      o00 = fmaf(p0, v0, o00);
      o01 = fmaf(p0, v1, o01);
      o02 = fmaf(p0, v2, o02);
      o03 = fmaf(p0, v3, o03);
      o10 = fmaf(p1, v0, o10);
      o11 = fmaf(p1, v1, o11);
      o12 = fmaf(p1, v2, o12);
      o13 = fmaf(p1, v3, o13);
    }
    __syncthreads();
  }

  // Final normalize and write [32, 64] -> dst_all[q_row, head, 64].
  const int qr0 = q_block + r0;
  if (qr0 < nq) {
    const float inv_l = s_l[r0] > 0.0f ? (1.0f / s_l[r0]) : 0.0f;
    float* out0 = dst_all +
                  (static_cast<std::size_t>(qr0) * static_cast<std::size_t>(heads) +
                   static_cast<std::size_t>(head)) *
                      kD64 +
                  d_base;
    *reinterpret_cast<float4*>(out0) = float4{o00 * inv_l, o01 * inv_l, o02 * inv_l, o03 * inv_l};
  }
  const int qr1 = q_block + r1;
  if (qr1 < nq) {
    const float inv_l = s_l[r1] > 0.0f ? (1.0f / s_l[r1]) : 0.0f;
    float* out1 = dst_all +
                  (static_cast<std::size_t>(qr1) * static_cast<std::size_t>(heads) +
                   static_cast<std::size_t>(head)) *
                      kD64 +
                  d_base;
    *reinterpret_cast<float4*>(out1) = float4{o10 * inv_l, o11 * inv_l, o12 * inv_l, o13 * inv_l};
  }
}

// Coalesced single-query decode attention for D=64 when K and V are transposed
// (nb1 == sizeof(float), contiguous along kv): 32 lanes read 32 contiguous kv
// positions per d -> 100% coalesced memory reads.
__global__ void FlashDecodeF32D64TransposedKernel(
    const float* __restrict__ q_all, const char* __restrict__ k_all, const char* __restrict__ v_all,
    const char* __restrict__ mask_all, float* __restrict__ dst_all, int nk, int heads, int kv_heads,
    float scale, std::size_t k_nb0, std::size_t k_nb2, std::size_t v_nb0, std::size_t v_nb2,
    std::size_t m_nb0) {
  constexpr int kWarps = 16;
  __shared__ float s_q[kD64];
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_o[kWarps][kD64];

  const int head = static_cast<int>(blockIdx.x);
  const int kv_head = head / (heads / kv_heads);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < kD64) {
    s_q[tid] = q_all[static_cast<std::size_t>(head) * kD64 + tid] * scale;
  }
  __syncthreads();

  const char* k_head = k_all + static_cast<std::size_t>(kv_head) * k_nb2;
  const char* v_head = v_all + static_cast<std::size_t>(kv_head) * v_nb2;

  float m_w = -INFINITY;
  float l_w = 0.0f;
  float o_acc[2] = {0.0f, 0.0f};  // lane holds d0=lane, d1=lane+32

  for (int kv_base = warp * 32; kv_base < nk; kv_base += kWarps * 32) {
    const int kv = kv_base + lane;
    const bool valid = kv < nk;
    float dot = 0.0f;
    if (valid) {
#pragma unroll 4
      for (int d = 0; d < kD64; ++d) {
        const float* kp =
            reinterpret_cast<const float*>(k_head + static_cast<std::size_t>(d) * k_nb0);
        dot = fmaf(s_q[d], kp[kv], dot);
      }
      if (mask_all) {
        dot += *reinterpret_cast<const float*>(mask_all + static_cast<std::size_t>(kv) * m_nb0);
      }
    } else {
      dot = -INFINITY;
    }

    float tile_max = dot;
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffU, tile_max, 16));
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffU, tile_max, 8));
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffU, tile_max, 4));
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffU, tile_max, 2));
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffU, tile_max, 1));

    const float m_new = fmaxf(m_w, tile_max);
    const float alpha = (m_w == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_w - m_new);
    const float p = (valid && m_new != -INFINITY) ? expf(dot - m_new) : 0.0f;

    float tile_sum = p;
    tile_sum += __shfl_xor_sync(0xffffffffU, tile_sum, 16);
    tile_sum += __shfl_xor_sync(0xffffffffU, tile_sum, 8);
    tile_sum += __shfl_xor_sync(0xffffffffU, tile_sum, 4);
    tile_sum += __shfl_xor_sync(0xffffffffU, tile_sum, 2);
    tile_sum += __shfl_xor_sync(0xffffffffU, tile_sum, 1);

    l_w = l_w * alpha + tile_sum;
    o_acc[0] *= alpha;
    o_acc[1] *= alpha;
    m_w = m_new;

    // Accumulate sum_kv(p * v[d, kv]) for d = 0..63, 4 dims in parallel to overlap
    // warp-shuffle chains and memory loads.
#pragma unroll 4
    for (int d = 0; d < kD64; d += 4) {
      float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
      if (valid) {
        pv0 = p *
              reinterpret_cast<const float*>(v_head + static_cast<std::size_t>(d + 0) * v_nb0)[kv];
        pv1 = p *
              reinterpret_cast<const float*>(v_head + static_cast<std::size_t>(d + 1) * v_nb0)[kv];
        pv2 = p *
              reinterpret_cast<const float*>(v_head + static_cast<std::size_t>(d + 2) * v_nb0)[kv];
        pv3 = p *
              reinterpret_cast<const float*>(v_head + static_cast<std::size_t>(d + 3) * v_nb0)[kv];
      }
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        pv0 += __shfl_xor_sync(0xffffffffU, pv0, off);
        pv1 += __shfl_xor_sync(0xffffffffU, pv1, off);
        pv2 += __shfl_xor_sync(0xffffffffU, pv2, off);
        pv3 += __shfl_xor_sync(0xffffffffU, pv3, off);
      }
      const int base_lane = d & 31;
      const int hi = d >> 5;
      if (lane == base_lane + 0) o_acc[hi] += pv0;
      if (lane == base_lane + 1) o_acc[hi] += pv1;
      if (lane == base_lane + 2) o_acc[hi] += pv2;
      if (lane == base_lane + 3) o_acc[hi] += pv3;
    }
  }

  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
  s_o[warp][lane] = o_acc[0];
  s_o[warp][lane + 32] = o_acc[1];
  __syncthreads();

  if (warp == 0) {
    float m_tot = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) m_tot = fmaxf(m_tot, s_m[w]);
    float l_tot = 0.0f;
    float out0 = 0.0f;
    float out1 = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float scale_w =
          (s_m[w] == -INFINITY || m_tot == -INFINITY) ? 0.0f : expf(s_m[w] - m_tot);
      l_tot += s_l[w] * scale_w;
      out0 = fmaf(s_o[w][lane], scale_w, out0);
      out1 = fmaf(s_o[w][lane + 32], scale_w, out1);
    }
    const float inv_l = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
    float* out_ptr = dst_all + static_cast<std::size_t>(head) * kD64;
    out_ptr[lane] = out0 * inv_l;
    out_ptr[lane + 32] = out1 * inv_l;
  }
}

constexpr int kD64DecodeSplits = 4;
constexpr int kD64PartialStride = kD64 + 2;  // [m, l, o[0..63]]

// Split-K coalesced single-query decode attention for D=64 when K and V are
// transposed: grid(heads, kD64DecodeSplits) keeps all SMs busy even when
// heads < SM count (e.g. 20 heads * 4 splits = 80 blocks on 48 SMs).
__global__ void FlashDecodeF32D64TransposedSplitKernel(
    const float* __restrict__ q_all, const char* __restrict__ k_all, const char* __restrict__ v_all,
    const char* __restrict__ mask_all, float* __restrict__ partials, int nk, int heads,
    int kv_heads, float scale, std::size_t k_nb0, std::size_t k_nb2, std::size_t v_nb0,
    std::size_t v_nb2, std::size_t m_nb0) {
  constexpr int kWarps = 8;
  __shared__ float s_q[kD64];
  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_o[kWarps][kD64];

  const int head = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int kv_head = head / (heads / kv_heads);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < kD64) {
    s_q[tid] = q_all[static_cast<std::size_t>(head) * kD64 + tid] * scale;
  }
  __syncthreads();

  const int chunk = (((nk + kD64DecodeSplits - 1) / kD64DecodeSplits) + 31) & ~31;
  const int kv_start = split * chunk;
  const int kv_end = min(nk, kv_start + chunk);

  const char* k_head = k_all + static_cast<std::size_t>(kv_head) * k_nb2;
  const char* v_head = v_all + static_cast<std::size_t>(kv_head) * v_nb2;

  float m_w = -INFINITY;
  float l_w = 0.0f;
  float o_acc[2] = {0.0f, 0.0f};

  for (int kv_base = kv_start + warp * 32; kv_base < kv_end; kv_base += kWarps * 32) {
    const int kv = kv_base + lane;
    const bool valid = kv < kv_end;
    float dot = 0.0f;
    if (valid) {
#pragma unroll 4
      for (int d = 0; d < kD64; ++d) {
        const float* kp =
            reinterpret_cast<const float*>(k_head + static_cast<std::size_t>(d) * k_nb0);
        dot = fmaf(s_q[d], kp[kv], dot);
      }
      if (mask_all) {
        dot += *reinterpret_cast<const float*>(mask_all + static_cast<std::size_t>(kv) * m_nb0);
      }
    } else {
      dot = -INFINITY;
    }

    float tile_max = dot;
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffU, tile_max, 16));
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffU, tile_max, 8));
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffU, tile_max, 4));
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffU, tile_max, 2));
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffU, tile_max, 1));

    const float m_new = fmaxf(m_w, tile_max);
    const float alpha = (m_w == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_w - m_new);
    const float p = (valid && m_new != -INFINITY) ? expf(dot - m_new) : 0.0f;

    float tile_sum = p;
    tile_sum += __shfl_xor_sync(0xffffffffU, tile_sum, 16);
    tile_sum += __shfl_xor_sync(0xffffffffU, tile_sum, 8);
    tile_sum += __shfl_xor_sync(0xffffffffU, tile_sum, 4);
    tile_sum += __shfl_xor_sync(0xffffffffU, tile_sum, 2);
    tile_sum += __shfl_xor_sync(0xffffffffU, tile_sum, 1);

    l_w = l_w * alpha + tile_sum;
    o_acc[0] *= alpha;
    o_acc[1] *= alpha;
    m_w = m_new;

#pragma unroll 4
    for (int d = 0; d < kD64; d += 4) {
      float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
      if (valid) {
        pv0 = p *
              reinterpret_cast<const float*>(v_head + static_cast<std::size_t>(d + 0) * v_nb0)[kv];
        pv1 = p *
              reinterpret_cast<const float*>(v_head + static_cast<std::size_t>(d + 1) * v_nb0)[kv];
        pv2 = p *
              reinterpret_cast<const float*>(v_head + static_cast<std::size_t>(d + 2) * v_nb0)[kv];
        pv3 = p *
              reinterpret_cast<const float*>(v_head + static_cast<std::size_t>(d + 3) * v_nb0)[kv];
      }
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        pv0 += __shfl_xor_sync(0xffffffffU, pv0, off);
        pv1 += __shfl_xor_sync(0xffffffffU, pv1, off);
        pv2 += __shfl_xor_sync(0xffffffffU, pv2, off);
        pv3 += __shfl_xor_sync(0xffffffffU, pv3, off);
      }
      const int base_lane = d & 31;
      const int hi = d >> 5;
      if (lane == base_lane + 0) o_acc[hi] += pv0;
      if (lane == base_lane + 1) o_acc[hi] += pv1;
      if (lane == base_lane + 2) o_acc[hi] += pv2;
      if (lane == base_lane + 3) o_acc[hi] += pv3;
    }
  }

  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = l_w;
  }
  s_o[warp][lane] = o_acc[0];
  s_o[warp][lane + 32] = o_acc[1];
  __syncthreads();

  if (warp == 0) {
    float m_tot = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) m_tot = fmaxf(m_tot, s_m[w]);
    float l_tot = 0.0f;
    float out0 = 0.0f;
    float out1 = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float scale_w =
          (s_m[w] == -INFINITY || m_tot == -INFINITY) ? 0.0f : expf(s_m[w] - m_tot);
      l_tot += s_l[w] * scale_w;
      out0 = fmaf(s_o[w][lane], scale_w, out0);
      out1 = fmaf(s_o[w][lane + 32], scale_w, out1);
    }
    float* p_out =
        partials + static_cast<std::size_t>(head * kD64DecodeSplits + split) * kD64PartialStride;
    if (lane == 0) {
      p_out[0] = m_tot;
      p_out[1] = l_tot;
    }
    p_out[2 + lane] = out0;
    p_out[2 + lane + 32] = out1;
  }
}

__global__ void FlashDecodeF32D64CombineKernel(const float* __restrict__ partials,
                                               float* __restrict__ dst_all) {
  const int head = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);
  const float* base =
      partials + static_cast<std::size_t>(head * kD64DecodeSplits) * kD64PartialStride;
  float m_tot = -INFINITY;
#pragma unroll
  for (int s = 0; s < kD64DecodeSplits; ++s) {
    m_tot = fmaxf(m_tot, base[s * kD64PartialStride + 0]);
  }
  float l_tot = 0.0f;
  float out = 0.0f;
#pragma unroll
  for (int s = 0; s < kD64DecodeSplits; ++s) {
    const float ms = base[s * kD64PartialStride + 0];
    const float ls = base[s * kD64PartialStride + 1];
    const float scale_s = (ms == -INFINITY || m_tot == -INFINITY) ? 0.0f : expf(ms - m_tot);
    l_tot += ls * scale_s;
    out = fmaf(base[s * kD64PartialStride + 2 + d], scale_s, out);
  }
  const float inv_l = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
  dst_all[static_cast<std::size_t>(head) * kD64 + d] = out * inv_l;
}

// 128-bit vectorized split-K single-query decode attention for D=64 with packed
// F16 K and V ([64, nk, kv_heads]): 32 groups of 8 threads per block (256
// threads), each thread holding 8 elements of Q and O in registers, loading K
// and V as 128-bit uint4 (8 halfs), 3-step butterfly dot-product, zero shuffles
// for V.
__global__ void FlashDecodeF16KvD64SplitKernel(const float* __restrict__ q_all,
                                               const half* __restrict__ k_all,
                                               const half* __restrict__ v_all,
                                               float* __restrict__ partials, int nk, int heads,
                                               int kv_heads, float scale) {
  constexpr int kGroups = 32;  // 256 threads / 8 threads per key
  __shared__ float s_m[kGroups];
  __shared__ float s_l[kGroups];
  __shared__ float s_o[kGroups][kD64];

  const int head = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int kv_head = head / (heads / kv_heads);
  const int tid = static_cast<int>(threadIdx.x);
  const int group = tid >> 3;  // 0..31
  const int t8 = tid & 7;      // 0..7 (each holds 8 dims)
  const int d8 = t8 * 8;
  const unsigned group_mask = 0xffU << (tid & 24);

  const float* q_ptr = q_all + static_cast<std::size_t>(head) * kD64 + d8;
  const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
  const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4);
  const float qr[8] = {q0.x * scale, q0.y * scale, q0.z * scale, q0.w * scale,
                       q1.x * scale, q1.y * scale, q1.z * scale, q1.w * scale};

  const int chunk = (nk + kD64DecodeSplits - 1) / kD64DecodeSplits;
  const int kv_start = split * chunk;
  const int kv_end = min(nk, kv_start + chunk);

  const auto* k_head =
      reinterpret_cast<const uint4*>(k_all + static_cast<std::size_t>(kv_head) * nk * kD64);
  const auto* v_head =
      reinterpret_cast<const uint4*>(v_all + static_cast<std::size_t>(kv_head) * nk * kD64);

  float m_g = -INFINITY;
  float l_g = 0.0f;
  float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int kv = kv_start + group; kv < kv_end; kv += kGroups) {
    const uint4 uk = k_head[static_cast<std::size_t>(kv) * 8 + t8];
    const float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&uk.x));
    const float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&uk.y));
    const float2 k2 = __half22float2(*reinterpret_cast<const half2*>(&uk.z));
    const float2 k3 = __half22float2(*reinterpret_cast<const half2*>(&uk.w));
    float dot = fmaf(qr[0], k0.x, 0.0f);
    dot = fmaf(qr[1], k0.y, dot);
    dot = fmaf(qr[2], k1.x, dot);
    dot = fmaf(qr[3], k1.y, dot);
    dot = fmaf(qr[4], k2.x, dot);
    dot = fmaf(qr[5], k2.y, dot);
    dot = fmaf(qr[6], k3.x, dot);
    dot = fmaf(qr[7], k3.y, dot);
    dot += __shfl_xor_sync(group_mask, dot, 4);
    dot += __shfl_xor_sync(group_mask, dot, 2);
    dot += __shfl_xor_sync(group_mask, dot, 1);

    constexpr float kLog2e = 1.4426950408889634f;
    const float m_new = fmaxf(m_g, dot);
    const float alpha = (m_g == -INFINITY) ? 0.0f : exp2f((m_g - m_new) * kLog2e);
    const float p = exp2f((dot - m_new) * kLog2e);
    l_g = l_g * alpha + p;
    m_g = m_new;

    const uint4 uv = v_head[static_cast<std::size_t>(kv) * 8 + t8];
    const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&uv.x));
    const float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&uv.y));
    const float2 v2 = __half22float2(*reinterpret_cast<const half2*>(&uv.z));
    const float2 v3 = __half22float2(*reinterpret_cast<const half2*>(&uv.w));
    o_reg[0] = fmaf(p, v0.x, o_reg[0] * alpha);
    o_reg[1] = fmaf(p, v0.y, o_reg[1] * alpha);
    o_reg[2] = fmaf(p, v1.x, o_reg[2] * alpha);
    o_reg[3] = fmaf(p, v1.y, o_reg[3] * alpha);
    o_reg[4] = fmaf(p, v2.x, o_reg[4] * alpha);
    o_reg[5] = fmaf(p, v2.y, o_reg[5] * alpha);
    o_reg[6] = fmaf(p, v3.x, o_reg[6] * alpha);
    o_reg[7] = fmaf(p, v3.y, o_reg[7] * alpha);
  }

  if (t8 == 0) {
    s_m[group] = m_g;
    s_l[group] = l_g;
  }
  *reinterpret_cast<float4*>(&s_o[group][d8]) = float4{o_reg[0], o_reg[1], o_reg[2], o_reg[3]};
  *reinterpret_cast<float4*>(&s_o[group][d8 + 4]) = float4{o_reg[4], o_reg[5], o_reg[6], o_reg[7]};
  __syncthreads();

  if (tid < kD64) {
    float m_tot = -INFINITY;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) m_tot = fmaxf(m_tot, s_m[g]);
    float l_tot = 0.0f;
    float out = 0.0f;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const float mg = s_m[g];
      const float scale_g = (mg == -INFINITY || m_tot == -INFINITY) ? 0.0f : expf(mg - m_tot);
      l_tot += s_l[g] * scale_g;
      out = fmaf(s_o[g][tid], scale_g, out);
    }
    float* p_out =
        partials + static_cast<std::size_t>(head * kD64DecodeSplits + split) * kD64PartialStride;
    if (tid == 0) {
      p_out[0] = m_tot;
      p_out[1] = l_tot;
    }
    p_out[2 + tid] = out;
  }
}

std::uint64_t DecodeSplitScratchBytes(const ggml_tensor* node) {
  const auto* q = node->src[0];
  const auto* k = node->src[1];
  const auto* v = node->src[2];
  const bool kv_transposed = k->nb[1] == sizeof(float) && v->nb[1] == sizeof(float);
  if (q->ne[1] == 1 && kv_transposed && k->ne[1] >= 512 && q->ne[2] <= 32) {
    const std::uint64_t raw =
        static_cast<std::uint64_t>(q->ne[2]) * kD64DecodeSplits * kD64PartialStride * sizeof(float);
    return (raw + 255ULL) & ~255ULL;
  }
  return 0;
}
}  // namespace

std::expected<std::uint64_t, KernelFailure> PlanAttentionF32D64(const LaunchContext& /*launch*/,
                                                                const ggml_tensor* node) {
  if (auto checked = CheckAttentionF32D64(node); !checked) return std::unexpected(checked.error());
  return DecodeSplitScratchBytes(node);
}

std::expected<void, KernelFailure> AttentionF32D64(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckAttentionF32D64(node); !checked) return std::unexpected(checked.error());
  const auto* q = node->src[0];
  const auto* k = node->src[1];
  const auto* v = node->src[2];
  const auto* mask = node->src[3];
  const int nq = static_cast<int>(q->ne[1]);
  const int nk = static_cast<int>(k->ne[1]);
  const int heads = static_cast<int>(q->ne[2]);
  const int kv_heads = static_cast<int>(k->ne[2]);
  const float scale = detail::ParamF32(node, 0);
  const auto* q_ptr = static_cast<const float*>(q->data);
  const auto* k_ptr = static_cast<const char*>(k->data);
  const auto* v_ptr = static_cast<const char*>(v->data);
  const auto* m_ptr = mask ? static_cast<const char*>(mask->data) : nullptr;
  auto* dst_ptr = static_cast<float*>(node->data);
  const std::size_t m_nb0 = mask ? mask->nb[0] : 0;
  const std::size_t m_nb1 = mask ? mask->nb[1] : 0;
  const bool k_vec4 = k->nb[0] == sizeof(float) && (k->nb[1] % 16) == 0 && (k->nb[2] % 16) == 0 &&
                      (reinterpret_cast<std::uintptr_t>(k->data) % 16) == 0;
  const bool v_vec4 = v->nb[0] == sizeof(float) && (v->nb[1] % 16) == 0 && (v->nb[2] % 16) == 0 &&
                      (reinterpret_cast<std::uintptr_t>(v->data) % 16) == 0;
  const bool kv_transposed = k->nb[1] == sizeof(float) && v->nb[1] == sizeof(float);
  const bool v_transposed = v->nb[1] == sizeof(float);
  const std::uint64_t split_scratch = DecodeSplitScratchBytes(node);
  const bool use_split = split_scratch > 0 && split_scratch <= launch.workspace().size.value();
  const std::uint64_t run_scratch = use_split ? split_scratch : 0;
  return launch.Run(base::Bytes(run_scratch), [&](ggml_backend_cuda_context& context) {
    cudaStream_t stream = context.stream();
    if (nq == 1) {
      if (use_split) {
        ggml_cuda_pool_alloc<float> partials(
            context.pool(), static_cast<std::size_t>(heads) * kD64DecodeSplits * kD64PartialStride);
        const dim3 grid(static_cast<unsigned>(heads), kD64DecodeSplits);
        FlashDecodeF32D64TransposedSplitKernel<<<grid, 256, 0, stream>>>(
            q_ptr, k_ptr, v_ptr, m_ptr, partials.get(), nk, heads, kv_heads, scale, k->nb[0],
            k->nb[2], v->nb[0], v->nb[2], m_nb0);
        FlashDecodeF32D64CombineKernel<<<static_cast<unsigned>(heads), kD64, 0, stream>>>(
            partials.get(), dst_ptr);
      } else if (kv_transposed) {
        FlashDecodeF32D64TransposedKernel<<<static_cast<unsigned>(heads), 512, 0, stream>>>(
            q_ptr, k_ptr, v_ptr, m_ptr, dst_ptr, nk, heads, kv_heads, scale, k->nb[0], k->nb[2],
            v->nb[0], v->nb[2], m_nb0);
      } else {
        FlashDecodeF32D64Kernel<<<static_cast<unsigned>(heads), 256, 0, stream>>>(
            q_ptr, k_ptr, v_ptr, m_ptr, dst_ptr, nk, heads, kv_heads, scale, k->nb[0], k->nb[1],
            k->nb[2], v->nb[0], v->nb[1], v->nb[2], m_nb0);
      }
    } else if (nq >= 16) {
      const dim3 grid(static_cast<unsigned>((nq + 31) / 32), static_cast<unsigned>(heads));
      FlashForwardF32D64ExactKernel<<<grid, 256, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, m_ptr, dst_ptr, nq, nk, heads, kv_heads, scale, k->nb[0], k->nb[1],
          k->nb[2], v->nb[0], v->nb[1], v->nb[2], m_nb0, m_nb1, k_vec4, v_vec4, v_transposed);
    } else {
      const dim3 grid(static_cast<unsigned>((nq + kD64Br - 1) / kD64Br),
                      static_cast<unsigned>(heads));
      FlashForwardF32D64Kernel<<<grid, kD64Threads, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, m_ptr, dst_ptr, nq, nk, heads, kv_heads, scale, k->nb[0], k->nb[1],
          k->nb[2], v->nb[0], v->nb[1], v->nb[2], m_nb0, m_nb1, k_vec4, v_vec4);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<std::uint64_t, KernelFailure> PlanAttentionF16KvD64(const LaunchContext& /*launch*/,
                                                                  const ggml_tensor* node) {
  if (auto checked = CheckAttentionF16KvD64(node); !checked)
    return std::unexpected(checked.error());
  const std::uint64_t raw = static_cast<std::uint64_t>(node->src[0]->ne[2]) * kD64DecodeSplits *
                            kD64PartialStride * sizeof(float);
  return (raw + 255ULL) & ~255ULL;
}

std::expected<void, KernelFailure> AttentionF16KvD64(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckAttentionF16KvD64(node); !checked)
    return std::unexpected(checked.error());
  const auto* q = node->src[0];
  const auto* k = node->src[1];
  const auto* v = node->src[2];
  const int nk = static_cast<int>(k->ne[1]);
  const int heads = static_cast<int>(q->ne[2]);
  const int kv_heads = static_cast<int>(k->ne[2]);
  const float scale = detail::ParamF32(node, 0);
  const std::uint64_t raw =
      static_cast<std::uint64_t>(heads) * kD64DecodeSplits * kD64PartialStride * sizeof(float);
  const std::uint64_t scratch = (raw + 255ULL) & ~255ULL;
  if (scratch > launch.workspace().size.value())
    return detail::Rejected("F16-KV D64 attention exceeds lent scratch");
  return launch.Run(base::Bytes(scratch), [=](ggml_backend_cuda_context& context) {
    cudaStream_t stream = context.stream();
    ggml_cuda_pool_alloc<float> partials(
        context.pool(), static_cast<std::size_t>(heads) * kD64DecodeSplits * kD64PartialStride);
    const dim3 grid(static_cast<unsigned>(heads), kD64DecodeSplits);
    FlashDecodeF16KvD64SplitKernel<<<grid, 256, 0, stream>>>(
        static_cast<const float*>(q->data), static_cast<const half*>(k->data),
        static_cast<const half*>(v->data), partials.get(), nk, heads, kv_heads, scale);
    FlashDecodeF32D64CombineKernel<<<static_cast<unsigned>(heads), kD64, 0, stream>>>(
        partials.get(), static_cast<float*>(node->data));
    CUDA_CHECK(cudaGetLastError());
  });
}

namespace {
__device__ __forceinline__ std::uint32_t FloatToTf32(float x) {
#if __CUDA_ARCH__ >= 800
  std::uint32_t out;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(x));
  return out;
#else
  return __float_as_uint(x);
#endif
}

__device__ __forceinline__ void MmaTf32(float (&d)[4], const std::uint32_t (&a)[4],
                                        std::uint32_t b0, std::uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
#endif
}

template <int kD>
inline constexpr bool kFlashTf32FourBlocks = (kD < 96);

template <int kD, bool kOutBf16 = false>
__global__ void __launch_bounds__(kFlashTf32FourBlocks<kD> ? 128 : 256,
                                  kFlashTf32FourBlocks<kD> ? 4 : 2)
    FlashForwardTf32Kernel(const float* __restrict__ q_all, const char* __restrict__ k_all,
                           const char* __restrict__ v_all, const char* __restrict__ mask_all,
                           void* __restrict__ dst_raw, int nq, int nk, int heads, int kv_heads,
                           float scale, std::size_t k_nb0, std::size_t k_nb1, std::size_t k_nb2,
                           std::size_t k_nb3, std::size_t v_nb0, std::size_t v_nb1,
                           std::size_t v_nb2, std::size_t v_nb3, std::size_t m_nb0,
                           std::size_t m_nb1, std::size_t m_nb3, bool mask_batched, bool k_vec4,
                           bool k_transposed, bool v_vec4, bool v_transposed) {
  constexpr int kWarps = kFlashTf32FourBlocks<kD> ? 4 : 8;
  constexpr int kThreads = kWarps * 32;
  constexpr int kBq = kWarps * 16;
  constexpr int kPadK = (kD % 8 == 4) ? kD : (kD + 4);
  constexpr int kPadV = (kD % 16 == 8) ? kD : (kD + 8);
  constexpr int kBk = 32;
  constexpr int kNt = kBk / 8;
  constexpr int kChunks = kD / 8;
  constexpr float kLog2e = 1.4426950408889634f;
  const float scale_log2 = scale * kLog2e;

  alignas(16) __shared__ std::uint32_t s_k[kBk][kPadK];
  alignas(16) __shared__ std::uint32_t s_v[kBk][kPadV];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tig = lane & 3;

  const int q_block = static_cast<int>(blockIdx.x) * kBq;
  const int head = static_cast<int>(blockIdx.y);
  const int batch = static_cast<int>(blockIdx.z);
  const int kv_head = head / (heads / kv_heads);

  const int m0 = q_block + warp * 16;
  const int r0 = m0 + group_id;
  const int r1 = m0 + group_id + 8;

  const float* q_head = q_all + (static_cast<std::size_t>(batch) * static_cast<std::size_t>(heads) +
                                 static_cast<std::size_t>(head)) *
                                    static_cast<std::size_t>(nq) * kD;
  const char* k_head =
      k_all + static_cast<std::size_t>(batch) * k_nb3 + static_cast<std::size_t>(kv_head) * k_nb2;
  const char* v_head =
      v_all + static_cast<std::size_t>(batch) * v_nb3 + static_cast<std::size_t>(kv_head) * v_nb2;
  const char* mask_batch =
      mask_all ? (mask_all + (mask_batched ? static_cast<std::size_t>(batch) * m_nb3 : 0))
               : nullptr;

  // Load Q tile into registers and convert to TF32 once (pre-scaled by scale * log2(e)).
  std::uint32_t q_reg[kChunks][4];
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int d0 = c * 8 + tig;
    const int d1 = d0 + 4;
    q_reg[c][0] =
        (r0 < nq) ? FloatToTf32(q_head[static_cast<std::size_t>(r0) * kD + d0] * scale_log2) : 0U;
    q_reg[c][1] =
        (r1 < nq) ? FloatToTf32(q_head[static_cast<std::size_t>(r1) * kD + d0] * scale_log2) : 0U;
    q_reg[c][2] =
        (r0 < nq) ? FloatToTf32(q_head[static_cast<std::size_t>(r0) * kD + d1] * scale_log2) : 0U;
    q_reg[c][3] =
        (r1 < nq) ? FloatToTf32(q_head[static_cast<std::size_t>(r1) * kD + d1] * scale_log2) : 0U;
  }

  float o[kChunks][4];
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    o[c][0] = 0.0f;
    o[c][1] = 0.0f;
    o[c][2] = 0.0f;
    o[c][3] = 0.0f;
  }
  float m0_val = -INFINITY;
  float m1_val = -INFINITY;
  float l0_val = 0.0f;
  float l1_val = 0.0f;

  constexpr int kDVec4 = kD / 4;
  constexpr int kTotalVec4 = kBk * kDVec4;
  constexpr int kTotalElems = kBk * kD;

  for (int kv_base = 0; kv_base < nk; kv_base += kBk) {
    const int tile_len = min(kBk, nk - kv_base);

    // 1. Cooperative load of K[tile_len, kD] -> s_k (TF32).
    if (k_vec4) {
      if (tile_len == kBk) {
#pragma unroll
        for (int idx = tid; idx < kTotalVec4; idx += kThreads) {
          const int row = idx / kDVec4;
          const int d4 = (idx % kDVec4) * 4;
          const float4 kv4 = *reinterpret_cast<const float4*>(
              k_head + static_cast<std::size_t>(kv_base + row) * k_nb1 +
              static_cast<std::size_t>(d4) * sizeof(float));
          *reinterpret_cast<uint4*>(&s_k[row][d4]) = make_uint4(
              FloatToTf32(kv4.x), FloatToTf32(kv4.y), FloatToTf32(kv4.z), FloatToTf32(kv4.w));
        }
      } else {
#pragma unroll
        for (int idx = tid; idx < kTotalVec4; idx += kThreads) {
          const int row = idx / kDVec4;
          const int d4 = (idx % kDVec4) * 4;
          uint4 packed{0U, 0U, 0U, 0U};
          if (row < tile_len) {
            const float4 kv4 = *reinterpret_cast<const float4*>(
                k_head + static_cast<std::size_t>(kv_base + row) * k_nb1 +
                static_cast<std::size_t>(d4) * sizeof(float));
            packed = make_uint4(FloatToTf32(kv4.x), FloatToTf32(kv4.y), FloatToTf32(kv4.z),
                                FloatToTf32(kv4.w));
          }
          *reinterpret_cast<uint4*>(&s_k[row][d4]) = packed;
        }
      }
    } else if (k_transposed) {
      for (int d = warp; d < kD; d += kWarps) {
        const float* kp =
            reinterpret_cast<const float*>(k_head + static_cast<std::size_t>(d) * k_nb0) + kv_base;
#pragma unroll
        for (int r = lane; r < kBk; r += 32) {
          s_k[r][d] = (r < tile_len) ? FloatToTf32(kp[r]) : 0U;
        }
      }
    } else {
      for (int idx = tid; idx < kTotalElems; idx += kThreads) {
        const int row = idx / kD;
        const int d = idx % kD;
        s_k[row][d] = (row < tile_len)
                          ? FloatToTf32(LoadF32Strided(k_head, d, kv_base + row, k_nb0, k_nb1))
                          : 0U;
      }
    }

    // 2. Cooperative load of V[tile_len, kD] -> s_v (TF32).
    if (v_vec4) {
      if (tile_len == kBk) {
#pragma unroll
        for (int idx = tid; idx < kTotalVec4; idx += kThreads) {
          const int row = idx / kDVec4;
          const int d4 = (idx % kDVec4) * 4;
          const float4 vv4 = *reinterpret_cast<const float4*>(
              v_head + static_cast<std::size_t>(kv_base + row) * v_nb1 +
              static_cast<std::size_t>(d4) * sizeof(float));
          *reinterpret_cast<uint4*>(&s_v[row][d4]) = make_uint4(
              FloatToTf32(vv4.x), FloatToTf32(vv4.y), FloatToTf32(vv4.z), FloatToTf32(vv4.w));
        }
      } else {
#pragma unroll
        for (int idx = tid; idx < kTotalVec4; idx += kThreads) {
          const int row = idx / kDVec4;
          const int d4 = (idx % kDVec4) * 4;
          uint4 packed{0U, 0U, 0U, 0U};
          if (row < tile_len) {
            const float4 vv4 = *reinterpret_cast<const float4*>(
                v_head + static_cast<std::size_t>(kv_base + row) * v_nb1 +
                static_cast<std::size_t>(d4) * sizeof(float));
            packed = make_uint4(FloatToTf32(vv4.x), FloatToTf32(vv4.y), FloatToTf32(vv4.z),
                                FloatToTf32(vv4.w));
          }
          *reinterpret_cast<uint4*>(&s_v[row][d4]) = packed;
        }
      }
    } else if (v_transposed) {
      for (int d = warp; d < kD; d += kWarps) {
        const float* vp =
            reinterpret_cast<const float*>(v_head + static_cast<std::size_t>(d) * v_nb0) + kv_base;
#pragma unroll
        for (int r = lane; r < kBk; r += 32) {
          s_v[r][d] = (r < tile_len) ? FloatToTf32(vp[r]) : 0U;
        }
      }
    } else {
      for (int idx = tid; idx < kTotalElems; idx += kThreads) {
        const int row = idx / kD;
        const int d = idx % kD;
        s_v[row][d] = (row < tile_len)
                          ? FloatToTf32(LoadF32Strided(v_head, d, kv_base + row, v_nb0, v_nb1))
                          : 0U;
      }
    }
    __syncthreads();

    // 3. S = Q @ K^T via TF32 m16n8k8 MMA (kNt n-tiles of 8 cols = kBk cols).
    // Skip MMA + softmax compute for warps whose entire 16-row Q tile is out of bounds
    // (e.g., tail CTA of CLS-token ViTs where nq = K*64 + 1); they still participate in
    // cooperative K/V loads and __syncthreads() above/below.
    if (m0 < nq) {
      float s[kNt][4];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        s[nt][0] = 0.0f;
        s[nt][1] = 0.0f;
        s[nt][2] = 0.0f;
        s[nt][3] = 0.0f;
      }
#pragma unroll
      for (int c = 0; c < kChunks; ++c) {
        const int d0 = c * 8;
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const int col = nt * 8 + group_id;
          const std::uint32_t b0 = s_k[col][d0 + tig];
          const std::uint32_t b1 = s_k[col][d0 + tig + 4];
          MmaTf32(s[nt], q_reg[c], b0, b1);
        }
      }

      // Apply boundary & optional additive mask, and find tile row maxima.
      float rm0 = -INFINITY;
      float rm1 = -INFINITY;
      const bool interior_unmasked = (tile_len == kBk && mask_batch == nullptr);
      if (interior_unmasked) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
          rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const int c0 = nt * 8 + tig * 2;
          const int c1 = c0 + 1;
          if (c0 >= tile_len) {
            s[nt][0] = -INFINITY;
            s[nt][2] = -INFINITY;
          } else if (mask_batch) {
            if (r0 < nq) {
              s[nt][0] += *reinterpret_cast<const float*>(
                              mask_batch + static_cast<std::size_t>(r0) * m_nb1 +
                              static_cast<std::size_t>(kv_base + c0) * m_nb0) *
                          kLog2e;
            }
            if (r1 < nq) {
              s[nt][2] += *reinterpret_cast<const float*>(
                              mask_batch + static_cast<std::size_t>(r1) * m_nb1 +
                              static_cast<std::size_t>(kv_base + c0) * m_nb0) *
                          kLog2e;
            }
          }
          if (c1 >= tile_len) {
            s[nt][1] = -INFINITY;
            s[nt][3] = -INFINITY;
          } else if (mask_batch) {
            if (r0 < nq) {
              s[nt][1] += *reinterpret_cast<const float*>(
                              mask_batch + static_cast<std::size_t>(r0) * m_nb1 +
                              static_cast<std::size_t>(kv_base + c1) * m_nb0) *
                          kLog2e;
            }
            if (r1 < nq) {
              s[nt][3] += *reinterpret_cast<const float*>(
                              mask_batch + static_cast<std::size_t>(r1) * m_nb1 +
                              static_cast<std::size_t>(kv_base + c1) * m_nb0) *
                          kLog2e;
            }
          }
          rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
          rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
        }
      }
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffU, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffU, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffU, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffU, rm1, 2));

      const float m_new0 = fmaxf(m0_val, rm0);
      const float m_new1 = fmaxf(m1_val, rm1);
      const float alpha0 =
          (m0_val == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(m0_val - m_new0);
      const float alpha1 =
          (m1_val == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(m1_val - m_new1);

#pragma unroll
      for (int c = 0; c < kChunks; ++c) {
        o[c][0] *= alpha0;
        o[c][1] *= alpha0;
        o[c][2] *= alpha1;
        o[c][3] *= alpha1;
      }

      float rs0 = 0.0f;
      float rs1 = 0.0f;
      std::uint32_t p_tf32[kNt][4];
      if (interior_unmasked) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const float p0 = exp2f(s[nt][0] - m_new0);
          const float p1 = exp2f(s[nt][1] - m_new0);
          const float p2 = exp2f(s[nt][2] - m_new1);
          const float p3 = exp2f(s[nt][3] - m_new1);
          rs0 += p0 + p1;
          rs1 += p2 + p3;
          p_tf32[nt][0] = FloatToTf32(p0);
          p_tf32[nt][1] = FloatToTf32(p1);
          p_tf32[nt][2] = FloatToTf32(p2);
          p_tf32[nt][3] = FloatToTf32(p3);
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const int c0 = nt * 8 + tig * 2;
          const int c1 = c0 + 1;
          const float p0 = (c0 < tile_len && m_new0 != -INFINITY) ? exp2f(s[nt][0] - m_new0) : 0.0f;
          const float p1 = (c1 < tile_len && m_new0 != -INFINITY) ? exp2f(s[nt][1] - m_new0) : 0.0f;
          const float p2 = (c0 < tile_len && m_new1 != -INFINITY) ? exp2f(s[nt][2] - m_new1) : 0.0f;
          const float p3 = (c1 < tile_len && m_new1 != -INFINITY) ? exp2f(s[nt][3] - m_new1) : 0.0f;
          rs0 += p0 + p1;
          rs1 += p2 + p3;
          p_tf32[nt][0] = FloatToTf32(p0);
          p_tf32[nt][1] = FloatToTf32(p1);
          p_tf32[nt][2] = FloatToTf32(p2);
          p_tf32[nt][3] = FloatToTf32(p3);
        }
      }
      rs0 += __shfl_xor_sync(0xffffffffU, rs0, 1);
      rs0 += __shfl_xor_sync(0xffffffffU, rs0, 2);
      rs1 += __shfl_xor_sync(0xffffffffU, rs1, 1);
      rs1 += __shfl_xor_sync(0xffffffffU, rs1, 2);

      l0_val = l0_val * alpha0 + rs0;
      l1_val = l1_val * alpha1 + rs1;
      m0_val = m_new0;
      m1_val = m_new1;

      // 4. O += P @ V via TF32 m16n8k8 MMA (kNt k-steps of 8).
      const int base_lane = group_id * 4;
      const int src_lo = base_lane + (tig >> 1);
      const int src_hi = base_lane + (tig >> 1) + 2;
#pragma unroll
      for (int ks = 0; ks < kNt; ++ks) {
        const std::uint32_t r0_lo_0 = __shfl_sync(0xffffffffU, p_tf32[ks][0], src_lo);
        const std::uint32_t r0_lo_1 = __shfl_sync(0xffffffffU, p_tf32[ks][1], src_lo);
        const std::uint32_t r1_lo_0 = __shfl_sync(0xffffffffU, p_tf32[ks][2], src_lo);
        const std::uint32_t r1_lo_1 = __shfl_sync(0xffffffffU, p_tf32[ks][3], src_lo);
        const std::uint32_t r0_hi_0 = __shfl_sync(0xffffffffU, p_tf32[ks][0], src_hi);
        const std::uint32_t r0_hi_1 = __shfl_sync(0xffffffffU, p_tf32[ks][1], src_hi);
        const std::uint32_t r1_hi_0 = __shfl_sync(0xffffffffU, p_tf32[ks][2], src_hi);
        const std::uint32_t r1_hi_1 = __shfl_sync(0xffffffffU, p_tf32[ks][3], src_hi);
        const std::uint32_t a[4] = {(tig & 1) ? r0_lo_1 : r0_lo_0, (tig & 1) ? r1_lo_1 : r1_lo_0,
                                    (tig & 1) ? r0_hi_1 : r0_hi_0, (tig & 1) ? r1_hi_1 : r1_hi_0};
        const int k_row0 = ks * 8 + tig;
        const int k_row1 = k_row0 + 4;
#pragma unroll
        for (int dt = 0; dt < kChunks; ++dt) {
          const int d_col = dt * 8 + group_id;
          const std::uint32_t b0 = s_v[k_row0][d_col];
          const std::uint32_t b1 = s_v[k_row1][d_col];
          MmaTf32(o[dt], a, b0, b1);
        }
      }
    }
    __syncthreads();
  }

  // Final normalize and write dst_raw[batch, q_row, head, kD] in F32 or BF16.
  if (r0 < nq) {
    const float inv_l0 = l0_val > 0.0f ? (1.0f / l0_val) : 0.0f;
    const std::size_t off0 = ((static_cast<std::size_t>(batch) * static_cast<std::size_t>(nq) +
                               static_cast<std::size_t>(r0)) *
                                  static_cast<std::size_t>(heads) +
                              static_cast<std::size_t>(head)) *
                             kD;
#pragma unroll
    for (int dt = 0; dt < kChunks; ++dt) {
      const int d0 = dt * 8 + tig * 2;
      const float v0 = o[dt][0] * inv_l0;
      const float v1 = o[dt][1] * inv_l0;
      if constexpr (kOutBf16) {
        *reinterpret_cast<nv_bfloat162*>(static_cast<nv_bfloat16*>(dst_raw) + off0 + d0) =
            __float22bfloat162_rn(make_float2(v0, v1));
      } else {
        *reinterpret_cast<float2*>(static_cast<float*>(dst_raw) + off0 + d0) = float2{v0, v1};
      }
    }
  }
  if (r1 < nq) {
    const float inv_l1 = l1_val > 0.0f ? (1.0f / l1_val) : 0.0f;
    const std::size_t off1 = ((static_cast<std::size_t>(batch) * static_cast<std::size_t>(nq) +
                               static_cast<std::size_t>(r1)) *
                                  static_cast<std::size_t>(heads) +
                              static_cast<std::size_t>(head)) *
                             kD;
#pragma unroll
    for (int dt = 0; dt < kChunks; ++dt) {
      const int d0 = dt * 8 + tig * 2;
      const float v0 = o[dt][2] * inv_l1;
      const float v1 = o[dt][3] * inv_l1;
      if constexpr (kOutBf16) {
        *reinterpret_cast<nv_bfloat162*>(static_cast<nv_bfloat16*>(dst_raw) + off1 + d0) =
            __float22bfloat162_rn(make_float2(v0, v1));
      } else {
        *reinterpret_cast<float2*>(static_cast<float*>(dst_raw) + off1 + d0) = float2{v0, v1};
      }
    }
  }
}

template <int kD, bool kOutBf16>
void LaunchFlashForwardTf32(cudaStream_t stream, const float* q_ptr, const char* k_ptr,
                            const char* v_ptr, const char* m_ptr, void* dst_ptr, int nq, int nk,
                            int heads, int kv_heads, int batch, float scale, std::size_t k_nb0,
                            std::size_t k_nb1, std::size_t k_nb2, std::size_t k_nb3,
                            std::size_t v_nb0, std::size_t v_nb1, std::size_t v_nb2,
                            std::size_t v_nb3, std::size_t m_nb0, std::size_t m_nb1,
                            std::size_t m_nb3, bool mask_batched, bool k_vec4, bool k_transposed,
                            bool v_vec4, bool v_transposed) {
  constexpr int kBq = kFlashTf32FourBlocks<kD> ? 64 : 128;
  constexpr int kThreads = kFlashTf32FourBlocks<kD> ? 128 : 256;
  const dim3 grid(static_cast<unsigned>((nq + kBq - 1) / kBq), static_cast<unsigned>(heads),
                  static_cast<unsigned>(batch));
  FlashForwardTf32Kernel<kD, kOutBf16><<<grid, kThreads, 0, stream>>>(
      q_ptr, k_ptr, v_ptr, m_ptr, dst_ptr, nq, nk, heads, kv_heads, scale, k_nb0, k_nb1, k_nb2,
      k_nb3, v_nb0, v_nb1, v_nb2, v_nb3, m_nb0, m_nb1, m_nb3, mask_batched, k_vec4, k_transposed,
      v_vec4, v_transposed);
}
}  // namespace

std::expected<void, KernelFailure> AttentionTf32(LaunchContext& launch, ggml_tensor* node) {
  return AttentionTf32(launch, node, nullptr);
}

std::expected<void, KernelFailure> AttentionTf32(LaunchContext& launch, ggml_tensor* node,
                                                 ggml_tensor* bf16_out) {
  if (auto checked = CheckAttentionTf32(node, bf16_out); !checked)
    return std::unexpected(checked.error());
  const auto* q = node->src[0];
  const auto* k = node->src[1];
  const auto* v = node->src[2];
  const auto* mask = node->src[3];
  const int d = static_cast<int>(q->ne[0]);
  const int nq = static_cast<int>(q->ne[1]);
  const int nk = static_cast<int>(k->ne[1]);
  const int heads = static_cast<int>(q->ne[2]);
  const int kv_heads = static_cast<int>(k->ne[2]);
  const int batch = static_cast<int>(q->ne[3]);
  const float scale = detail::ParamF32(node, 0);
  const auto* q_ptr = static_cast<const float*>(q->data);
  const auto* k_ptr = static_cast<const char*>(k->data);
  const auto* v_ptr = static_cast<const char*>(v->data);
  const auto* m_ptr = mask ? static_cast<const char*>(mask->data) : nullptr;
  void* dst_ptr = bf16_out != nullptr ? bf16_out->data : node->data;
  const bool out_bf16 = bf16_out != nullptr;
  const std::size_t m_nb0 = mask ? mask->nb[0] : 0;
  const std::size_t m_nb1 = mask ? mask->nb[1] : 0;
  const std::size_t m_nb3 = mask ? mask->nb[3] : 0;
  const bool mask_batched = mask && mask->ne[3] == q->ne[3] && q->ne[3] > 1;
  const bool k_vec4 = k->nb[0] == sizeof(float) && (k->nb[1] % 16) == 0 && (k->nb[2] % 16) == 0 &&
                      (k->nb[3] % 16) == 0 && (reinterpret_cast<std::uintptr_t>(k->data) % 16) == 0;
  const bool v_vec4 = v->nb[0] == sizeof(float) && (v->nb[1] % 16) == 0 && (v->nb[2] % 16) == 0 &&
                      (v->nb[3] % 16) == 0 && (reinterpret_cast<std::uintptr_t>(v->data) % 16) == 0;
  const bool k_transposed = k->nb[1] == sizeof(float);
  const bool v_transposed = v->nb[1] == sizeof(float);
  return launch.Run(base::Bytes(0), [&](ggml_backend_cuda_context& context) {
    cudaStream_t stream = context.stream();
    const auto dispatch = [&]<int kChunks>() {
      if (out_bf16) {
        LaunchFlashForwardTf32<kChunks * 8, true>(
            stream, q_ptr, k_ptr, v_ptr, m_ptr, dst_ptr, nq, nk, heads, kv_heads, batch, scale,
            k->nb[0], k->nb[1], k->nb[2], k->nb[3], v->nb[0], v->nb[1], v->nb[2], v->nb[3], m_nb0,
            m_nb1, m_nb3, mask_batched, k_vec4, k_transposed, v_vec4, v_transposed);
      } else {
        LaunchFlashForwardTf32<kChunks * 8, false>(
            stream, q_ptr, k_ptr, v_ptr, m_ptr, dst_ptr, nq, nk, heads, kv_heads, batch, scale,
            k->nb[0], k->nb[1], k->nb[2], k->nb[3], v->nb[0], v->nb[1], v->nb[2], v->nb[3], m_nb0,
            m_nb1, m_nb3, mask_batched, k_vec4, k_transposed, v_vec4, v_transposed);
      }
    };
    switch (d / 8) {
      case 8:
        dispatch.template operator()<8>();
        break;
      case 9:
        dispatch.template operator()<9>();
        break;
      case 10:
        dispatch.template operator()<10>();
        break;
      case 11:
        dispatch.template operator()<11>();
        break;
      case 12:
        dispatch.template operator()<12>();
        break;
      case 13:
        dispatch.template operator()<13>();
        break;
      case 14:
        dispatch.template operator()<14>();
        break;
      case 15:
        dispatch.template operator()<15>();
        break;
      case 16:
        dispatch.template operator()<16>();
        break;
      default:
        break;
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

namespace {
constexpr int kRelWinWarps = 4;
constexpr int kRelWinThreads = kRelWinWarps * 32;
constexpr int kRelWinFastMax = 64;

template <int kMaxVecs>
__global__ void __launch_bounds__(kRelWinThreads)
    RelativeWindowAttnF32Vec4Kernel(const float4* __restrict__ q_all,
                                    const float4* __restrict__ k_all,
                                    const float4* __restrict__ v_all,
                                    const float4* __restrict__ rel_all,
                                    float4* __restrict__ dst_all, int d4, int t, int heads,
                                    int r_len, int window, float softcap) {
  __shared__ float s_scores[kRelWinWarps][kRelWinFastMax];

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int p = static_cast<int>(blockIdx.x) * kRelWinWarps + warp;
  const int head = static_cast<int>(blockIdx.y);
  if (p >= t || head >= heads) return;

  const std::size_t qkv_head_off =
      static_cast<std::size_t>(head) * static_cast<std::size_t>(t) * static_cast<std::size_t>(d4);
  const std::size_t rel_head_off = static_cast<std::size_t>(head) *
                                   static_cast<std::size_t>(r_len) * static_cast<std::size_t>(d4);
  const float4* q_head = q_all + qkv_head_off;
  const float4* k_head = k_all + qkv_head_off;
  const float4* v_head = v_all + qkv_head_off;
  const float4* rel_head = rel_all + rel_head_off;
  float4* out_head = dst_all + qkv_head_off;

  float4 q_reg[kMaxVecs];
  float4 o_reg[kMaxVecs];
#pragma unroll
  for (int v = 0; v < kMaxVecs; ++v) {
    const int idx = lane + v * 32;
    q_reg[v] = (idx < d4) ? q_head[static_cast<std::size_t>(p) * d4 + idx]
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    o_reg[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  const int count = min(p + 1, window);
  const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
  float m_max = -INFINITY;

  for (int m = 0; m < count; ++m) {
    const int c = p - m;
    const int r_idx = window - m;
    const float4* kc = k_head + static_cast<std::size_t>(c) * d4;
    const float4* rr = rel_head + static_cast<std::size_t>(r_idx) * d4;
    float dot = 0.0f;
#pragma unroll
    for (int v = 0; v < kMaxVecs; ++v) {
      const int idx = lane + v * 32;
      if (idx < d4) {
        const float4 kv = kc[idx];
        const float4 rv = rr[idx];
        dot = fmaf(q_reg[v].x, kv.x + rv.x, dot);
        dot = fmaf(q_reg[v].y, kv.y + rv.y, dot);
        dot = fmaf(q_reg[v].z, kv.z + rv.z, dot);
        dot = fmaf(q_reg[v].w, kv.w + rv.w, dot);
      }
    }
    dot += __shfl_xor_sync(0xffffffffU, dot, 16);
    dot += __shfl_xor_sync(0xffffffffU, dot, 8);
    dot += __shfl_xor_sync(0xffffffffU, dot, 4);
    dot += __shfl_xor_sync(0xffffffffU, dot, 2);
    dot += __shfl_xor_sync(0xffffffffU, dot, 1);
    const float s = (softcap > 0.0f) ? (softcap * tanhf(dot * inv_cap)) : dot;
    if (lane == 0) s_scores[warp][m] = s;
    m_max = fmaxf(m_max, s);
  }
  __syncwarp();

  float sum = 0.0f;
  for (int m = lane; m < count; m += 32) {
    const float w = expf(s_scores[warp][m] - m_max);
    s_scores[warp][m] = w;
    sum += w;
  }
  sum += __shfl_xor_sync(0xffffffffU, sum, 16);
  sum += __shfl_xor_sync(0xffffffffU, sum, 8);
  sum += __shfl_xor_sync(0xffffffffU, sum, 4);
  sum += __shfl_xor_sync(0xffffffffU, sum, 2);
  sum += __shfl_xor_sync(0xffffffffU, sum, 1);
  const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
  for (int m = lane; m < count; m += 32) {
    s_scores[warp][m] *= inv_sum;
  }
  __syncwarp();

  for (int m = 0; m < count; ++m) {
    const float prob = s_scores[warp][m];
    const float4* vc = v_head + static_cast<std::size_t>(p - m) * d4;
#pragma unroll
    for (int v = 0; v < kMaxVecs; ++v) {
      const int idx = lane + v * 32;
      if (idx < d4) {
        const float4 vv = vc[idx];
        o_reg[v].x = fmaf(prob, vv.x, o_reg[v].x);
        o_reg[v].y = fmaf(prob, vv.y, o_reg[v].y);
        o_reg[v].z = fmaf(prob, vv.z, o_reg[v].z);
        o_reg[v].w = fmaf(prob, vv.w, o_reg[v].w);
      }
    }
  }

  float4* op = out_head + static_cast<std::size_t>(p) * d4;
#pragma unroll
  for (int v = 0; v < kMaxVecs; ++v) {
    const int idx = lane + v * 32;
    if (idx < d4) op[idx] = o_reg[v];
  }
}

__global__ void __launch_bounds__(kRelWinThreads) RelativeWindowAttnF32GeneralKernel(
    const float* __restrict__ q_all, const float* __restrict__ k_all,
    const float* __restrict__ v_all, const float* __restrict__ rel_all, float* __restrict__ dst_all,
    int d, int t, int heads, int r_len, int window, float softcap) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int p = static_cast<int>(blockIdx.x) * kRelWinWarps + warp;
  const int head = static_cast<int>(blockIdx.y);
  if (p >= t || head >= heads) return;

  const std::size_t qkv_head_off =
      static_cast<std::size_t>(head) * static_cast<std::size_t>(t) * static_cast<std::size_t>(d);
  const std::size_t rel_head_off = static_cast<std::size_t>(head) *
                                   static_cast<std::size_t>(r_len) * static_cast<std::size_t>(d);
  const float* q_p = q_all + qkv_head_off + static_cast<std::size_t>(p) * d;
  const float* k_head = k_all + qkv_head_off;
  const float* v_head = v_all + qkv_head_off;
  const float* rel_head = rel_all + rel_head_off;
  float* out_p = dst_all + qkv_head_off + static_cast<std::size_t>(p) * d;

  const int count = min(p + 1, window);
  const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

  // Two-pass exact softmax over arbitrary d and window.
  float m_max = -INFINITY;
  for (int m = 0; m < count; ++m) {
    const float* kc = k_head + static_cast<std::size_t>(p - m) * d;
    const float* rr = rel_head + static_cast<std::size_t>(window - m) * d;
    float dot = 0.0f;
    for (int i = lane; i < d; i += 32) dot = fmaf(q_p[i], kc[i] + rr[i], dot);
    dot += __shfl_xor_sync(0xffffffffU, dot, 16);
    dot += __shfl_xor_sync(0xffffffffU, dot, 8);
    dot += __shfl_xor_sync(0xffffffffU, dot, 4);
    dot += __shfl_xor_sync(0xffffffffU, dot, 2);
    dot += __shfl_xor_sync(0xffffffffU, dot, 1);
    const float s = (softcap > 0.0f) ? (softcap * tanhf(dot * inv_cap)) : dot;
    m_max = fmaxf(m_max, s);
  }
  for (int i = lane; i < d; i += 32) out_p[i] = 0.0f;
  float l_sum = 0.0f;
  for (int m = 0; m < count; ++m) {
    const float* kc = k_head + static_cast<std::size_t>(p - m) * d;
    const float* rr = rel_head + static_cast<std::size_t>(window - m) * d;
    const float* vc = v_head + static_cast<std::size_t>(p - m) * d;
    float dot = 0.0f;
    for (int i = lane; i < d; i += 32) dot = fmaf(q_p[i], kc[i] + rr[i], dot);
    dot += __shfl_xor_sync(0xffffffffU, dot, 16);
    dot += __shfl_xor_sync(0xffffffffU, dot, 8);
    dot += __shfl_xor_sync(0xffffffffU, dot, 4);
    dot += __shfl_xor_sync(0xffffffffU, dot, 2);
    dot += __shfl_xor_sync(0xffffffffU, dot, 1);
    const float s = (softcap > 0.0f) ? (softcap * tanhf(dot * inv_cap)) : dot;
    const float w = expf(s - m_max);
    l_sum += w;
    for (int i = lane; i < d; i += 32) out_p[i] = fmaf(w, vc[i], out_p[i]);
  }
  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  for (int i = lane; i < d; i += 32) out_p[i] *= inv_l;
}
}  // namespace

std::expected<void, KernelFailure> RunRelativeWindowAttn(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckRelativeWindowAttn(node); !checked) return checked;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* rel = node->src[3];
  const int d = static_cast<int>(q->ne[0]);
  const int t = static_cast<int>(q->ne[1]);
  const int heads = static_cast<int>(q->ne[2]);
  const int r_len = static_cast<int>(rel->ne[1]);
  const int window = LlmpOpInt(node, 0);
  const float softcap = LlmpOpFloat(node, 1);
  const bool vec4_ok = (d % 4) == 0 && d <= 256 && window <= kRelWinFastMax &&
                       (reinterpret_cast<std::uintptr_t>(q->data) & 15U) == 0 &&
                       (reinterpret_cast<std::uintptr_t>(k->data) & 15U) == 0 &&
                       (reinterpret_cast<std::uintptr_t>(v->data) & 15U) == 0 &&
                       (reinterpret_cast<std::uintptr_t>(rel->data) & 15U) == 0 &&
                       (reinterpret_cast<std::uintptr_t>(node->data) & 15U) == 0;
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& context) {
    const dim3 grid(static_cast<unsigned>((t + kRelWinWarps - 1) / kRelWinWarps),
                    static_cast<unsigned>(heads));
    if (vec4_ok && d <= 128) {
      RelativeWindowAttnF32Vec4Kernel<1><<<grid, kRelWinThreads, 0, context.stream()>>>(
          static_cast<const float4*>(q->data), static_cast<const float4*>(k->data),
          static_cast<const float4*>(v->data), static_cast<const float4*>(rel->data),
          static_cast<float4*>(node->data), d / 4, t, heads, r_len, window, softcap);
    } else if (vec4_ok) {
      RelativeWindowAttnF32Vec4Kernel<2><<<grid, kRelWinThreads, 0, context.stream()>>>(
          static_cast<const float4*>(q->data), static_cast<const float4*>(k->data),
          static_cast<const float4*>(v->data), static_cast<const float4*>(rel->data),
          static_cast<float4*>(node->data), d / 4, t, heads, r_len, window, softcap);
    } else {
      RelativeWindowAttnF32GeneralKernel<<<grid, kRelWinThreads, 0, context.stream()>>>(
          static_cast<const float*>(q->data), static_cast<const float*>(k->data),
          static_cast<const float*>(v->data), static_cast<const float*>(rel->data),
          static_cast<float*>(node->data), d, t, heads, r_len, window, softcap);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}
}  // namespace llmp::kernels::ggml
