// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Turboderp
// SPDX-License-Identifier: MIT AND Apache-2.0

// Dense EXL3 MXFP8 reconstruction + CUTLASS block-scaled GEMM (mxfp8_recon.h).
// `reconstruct_had_mxfp8_kernel` adapts ExLlamaV3's `reconstruct_had_tile`
// (quant/reconstruct.cu, MIT, Copyright (c) 2023-2026 Turboderp) to quantize
// each reconstructed 128x128 tile directly into MXFP8 [N, K] E4M3 codes and
// swizzled E8M0 scales in shared memory, avoiding the 2 B/weight F16 buffer.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "execution/registry.h"
#include "kernels/device/mxfp8_cutlass.h"
#include "kernels/device/mxfp8_quant.cuh"
#include "kernels/exl3/mxfp8_recon.h"
#include "kernels/exl3/validate.h"
// ExLlamaV3 device headers require upstream's exact include order.
// clang-format off
#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "quant/exl3_dq.cuh"
#include "quant/hadamard_inner.cuh"
// clang-format on

namespace llmp::kernels::exl3 {
namespace {

constexpr int kReconThreads = 256;
constexpr int kQuantThreads = 256;

std::unexpected<KernelFailure> Rejected(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

std::unexpected<KernelFailure> Fault(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kUnknown, .detail = std::move(detail)});
}

constexpr std::uint64_t Round256(std::uint64_t bytes) { return (bytes + 255ULL) / 256ULL * 256ULL; }

__device__ __forceinline__ float4 Load4Values(const float* __restrict__ p) {
  return *reinterpret_cast<const float4*>(p);
}

__device__ __forceinline__ float4 Load4Values(const half* __restrict__ p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const half2 h0 = *reinterpret_cast<const half2*>(&u.x);
  const half2 h1 = *reinterpret_cast<const half2*>(&u.y);
  const float2 f0 = __half22float2(h0);
  const float2 f1 = __half22float2(h1);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Quantizes X [rows, k] (F16 or F32, row-major, k multiple of 128) into
// device::mxfp8::RowsLayout: `rows` rows of `k` E4M3 codes followed by
// swizzled E8M0 scales for PaddedRows(rows) rows (padding rows' scales
// zeroed).
//
// 8 consecutive lanes cooperatively quantize one 32-element MXFP8 block
// (4 blocks = 128 contiguous elements per warp):
//   - Each lane loads 4 contiguous elements (float4 for F32, uint2 for F16),
//     achieving 100% coalesced warp loads.
//   - 3 butterfly warp shuffles reduce amax across the 8 lanes.
//   - Each lane packs 4 E4M3 bytes into one uint32_t and stores coalesced
//     (128 contiguous bytes = 1 full cache line per warp).
//   - Lane 0 of each warp packs the 4 blocks' E8M0 scale bytes into one
//     aligned uint32_t store to the 128x4 SfAtom.
template <typename T>
__global__ __launch_bounds__(kQuantThreads) void QuantizeInputMxfp8Kernel(
    const T* __restrict__ x, std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales,
    int k, int rows, std::int64_t total_blocks) {
  const std::int64_t tid = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const std::int64_t block_idx = tid >> 3;
  if (block_idx >= total_blocks) {
    return;
  }
  const int group_lane = static_cast<int>(tid & 7);
  const int blocks_per_row = k >> 5;
  const auto r = static_cast<int>(block_idx / blocks_per_row);
  const auto b = static_cast<int>(block_idx % blocks_per_row);
  if (r >= rows) {
    if ((threadIdx.x & 31U) == 0U) {
      const std::uint64_t at =
          device::mxfp8::SfOffset(static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(b),
                                  static_cast<std::uint64_t>(blocks_per_row));
      *reinterpret_cast<std::uint32_t*>(scales + at) = 0U;
    }
    return;
  }
  const std::int64_t elem_offset = (static_cast<std::int64_t>(r) * k) +
                                   (static_cast<std::int64_t>(b) * 32) +
                                   (static_cast<std::int64_t>(group_lane) * 4);
  const float4 v = Load4Values(x + elem_offset);
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1));
  const std::uint32_t e = device::mxfp8::ScaleCode(amax);
  const float inverse = device::mxfp8::InverseScale(e);
  const std::uint32_t packed = device::mxfp8::Pack4(v.x, v.y, v.z, v.w, inverse);
  *reinterpret_cast<std::uint32_t*>(codes + elem_offset) = packed;
  const std::uint32_t e1 = __shfl_down_sync(0xffffffffU, e, 8);
  const std::uint32_t e2 = __shfl_down_sync(0xffffffffU, e, 16);
  const std::uint32_t e3 = __shfl_down_sync(0xffffffffU, e, 24);
  if ((threadIdx.x & 31U) == 0U) {
    const std::uint32_t packed_scales = e | (e1 << 8U) | (e2 << 16U) | (e3 << 24U);
    const std::uint64_t at =
        device::mxfp8::SfOffset(static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(b),
                                static_cast<std::uint64_t>(blocks_per_row));
    *reinterpret_cast<std::uint32_t*>(scales + at) = packed_scales;
  }
}

__device__ __forceinline__ float SiluSingle(float x) { return x / (1.0f + expf(-x)); }

template <Mxfp8GluKind kKind>
__device__ __forceinline__ float ApplyGlu(float gate, float up, float limit, float alpha) {
  if constexpr (kKind == Mxfp8GluKind::kSwiGluClamp) {
    gate = fminf(gate, limit);
    up = fmaxf(fminf(up, limit), -limit);
    return SiluSingle(gate) * up;
  } else if constexpr (kKind == Mxfp8GluKind::kSwiGluOai) {
    gate = fminf(gate, limit);
    up = fmaxf(fminf(up, limit), -limit);
    const float out_glu = gate / (1.0f + expf(-gate * alpha));
    return out_glu * (1.0f + up);
  } else {
    return SiluSingle(gate) * up;
  }
}

// Fuses GLU(gate, up) [rows, k] (F16 or F32, row-major, k multiple of 128)
// directly into device::mxfp8::RowsLayout (E4M3 codes + swizzled E8M0 scales
// for PaddedRows(rows) rows, padding rows' scales zeroed). Uses the same
// 8-lane-per-32-element-block coalesced layout as QuantizeInputMxfp8Kernel,
// eliminating the intermediate activation buffer DRAM round-trip.
template <typename T, Mxfp8GluKind kKind>
__global__ __launch_bounds__(kQuantThreads) void GluToMxfp8Kernel(
    const T* __restrict__ gate, const T* __restrict__ up, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, int k, int rows, std::int64_t total_blocks, float limit,
    float alpha) {
  const std::int64_t tid = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const std::int64_t block_idx = tid >> 3;
  if (block_idx >= total_blocks) {
    return;
  }
  const int group_lane = static_cast<int>(tid & 7);
  const int blocks_per_row = k >> 5;
  const auto r = static_cast<int>(block_idx / blocks_per_row);
  const auto b = static_cast<int>(block_idx % blocks_per_row);
  if (r >= rows) {
    if ((threadIdx.x & 31U) == 0U) {
      const std::uint64_t at =
          device::mxfp8::SfOffset(static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(b),
                                  static_cast<std::uint64_t>(blocks_per_row));
      *reinterpret_cast<std::uint32_t*>(scales + at) = 0U;
    }
    return;
  }
  const std::int64_t elem_offset = (static_cast<std::int64_t>(r) * k) +
                                   (static_cast<std::int64_t>(b) * 32) +
                                   (static_cast<std::int64_t>(group_lane) * 4);
  const float4 g = Load4Values(gate + elem_offset);
  const float4 u = Load4Values(up + elem_offset);
  const float4 v =
      make_float4(ApplyGlu<kKind>(g.x, u.x, limit, alpha), ApplyGlu<kKind>(g.y, u.y, limit, alpha),
                  ApplyGlu<kKind>(g.z, u.z, limit, alpha), ApplyGlu<kKind>(g.w, u.w, limit, alpha));
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1));
  const std::uint32_t e = device::mxfp8::ScaleCode(amax);
  const float inverse = device::mxfp8::InverseScale(e);
  const std::uint32_t packed = device::mxfp8::Pack4(v.x, v.y, v.z, v.w, inverse);
  *reinterpret_cast<std::uint32_t*>(codes + elem_offset) = packed;
  const std::uint32_t e1 = __shfl_down_sync(0xffffffffU, e, 8);
  const std::uint32_t e2 = __shfl_down_sync(0xffffffffU, e, 16);
  const std::uint32_t e3 = __shfl_down_sync(0xffffffffU, e, 24);
  if ((threadIdx.x & 31U) == 0U) {
    const std::uint32_t packed_scales = e | (e1 << 8U) | (e2 << 16U) | (e3 << 24U);
    const std::uint64_t at =
        device::mxfp8::SfOffset(static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(b),
                                static_cast<std::uint64_t>(blocks_per_row));
    *reinterpret_cast<std::uint32_t*>(scales + at) = packed_scales;
  }
}

// Reconstructs a 128 (K) x 128 (N) EXL3 tile with both 128-point Hadamard
// transforms and suh/svh scales, then quantizes each 32-K segment of every N
// row directly to MXFP8 [columns, k_total] E4M3 codes + swizzled E8M0 scales.
template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(kReconThreads) void reconstruct_had_mxfp8_kernel(
    std::uint8_t* __restrict__ b_codes, std::uint8_t* __restrict__ b_scales,
    const std::uint16_t* __restrict__ g_packed, const half* __restrict__ suh,
    const half* __restrict__ svh, int packed_blocks_n, int packed_n_offset, int k_total) {
  constexpr int packed_size = (16 * K) + (HALF ? 8 : 0);

  const int t = static_cast<int>(threadIdx.x);
  const int lane_id = t & 31;
  const int warp_id = t >> 5;
  const int kb = static_cast<int>(blockIdx.y);
  const int nb = static_cast<int>(blockIdx.x);
  const int n = nb * 8;

  __shared__ std::uint32_t s_packed[8][8][packed_size / 2];
  __shared__ half2 stile[128 * 64];

  const auto tix = [](int R, int q, int p) { return (R * 64) + ((q ^ ((R >> 2) & 31)) * 2) + p; };

  constexpr unsigned j_int4 = packed_size / 8;
  for (unsigned u = static_cast<unsigned>(t); u < 64U * j_int4; u += kReconThreads) {
    const unsigned j = u / (8U * j_int4);
    const unsigned r = u % (8U * j_int4);
    const std::uint16_t* gp =
        g_packed + (static_cast<std::size_t>(((kb * 8) + static_cast<int>(j)) * packed_blocks_n +
                                             packed_n_offset + n) *
                    packed_size);
    reinterpret_cast<int4*>(s_packed[j])[r] = reinterpret_cast<const int4*>(gp)[r];
  }
  __syncthreads();

  const DqLaneMeta<K, HALF> dq_meta(lane_id);
  const int r0_base = (lane_id & 3) << 1;
  const int c0 = lane_id >> 3;
  const int wn = warp_id & 7;
  const int q0 = ((wn * 8) + c0) >> 1;
  const int p0 = c0 & 1;
  const int q1 = ((wn * 8) + c0 + 4) >> 1;
  const int p1 = c0 & 1;

  for (int jj = 0; jj < 8; ++jj) {
    const int j = jj;
    FragB frag[2];
    dq_dispatch_pre<K, cb, HALF>(s_packed[j][wn], dq_meta, frag[0], frag[1]);

    const half2 n0 = __shfl_down_sync(0xFFFFFFFFU, frag[0][0], 4, 32);
    const half2 n1 = __shfl_down_sync(0xFFFFFFFFU, frag[0][1], 4, 32);
    const half2 n2 = __shfl_down_sync(0xFFFFFFFFU, frag[1][0], 4, 32);
    const half2 n3 = __shfl_down_sync(0xFFFFFFFFU, frag[1][1], 4, 32);

    if ((lane_id & 4) == 0) {
      const half2 m0 = __halves2half2(__low2half(frag[0][0]), __low2half(n0));
      const half2 m1 = __halves2half2(__high2half(frag[0][0]), __high2half(n0));
      const half2 m2 = __halves2half2(__low2half(frag[0][1]), __low2half(n1));
      const half2 m3 = __halves2half2(__high2half(frag[0][1]), __high2half(n1));
      const half2 m4 = __halves2half2(__low2half(frag[1][0]), __low2half(n2));
      const half2 m5 = __halves2half2(__high2half(frag[1][0]), __high2half(n2));
      const half2 m6 = __halves2half2(__low2half(frag[1][1]), __low2half(n3));
      const half2 m7 = __halves2half2(__high2half(frag[1][1]), __high2half(n3));
      const int r0 = (j << 4) + r0_base;
      const int r1 = r0 + 1;
      const int r2 = r0 + 8;
      const int r3 = r0 + 9;
      stile[tix(r0, q0, p0)] = m0;
      stile[tix(r1, q0, p0)] = m1;
      stile[tix(r2, q0, p0)] = m2;
      stile[tix(r3, q0, p0)] = m3;
      stile[tix(r0, q1, p1)] = m4;
      stile[tix(r1, q1, p1)] = m5;
      stile[tix(r2, q1, p1)] = m6;
      stile[tix(r3, q1, p1)] = m7;
    }
  }
  __syncthreads();

  const half2 rs2 = __float2half2_rn(kHadamardScale);
  constexpr int kChunksPerWarp = 32 / (kReconThreads / 32);
#pragma unroll
  for (int qq = 0; qq < kChunksPerWarp; ++qq) {
    const int q = (warp_id * kChunksPerWarp) + qq;
    const int qs = q ^ lane_id;
    half2 a[4];
    half2 b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const half4 v =
          *reinterpret_cast<const half4*>(stile + (((lane_id * 4) + i) * 64) + (qs * 2));
      a[i] = v.x;
      b[i] = v.y;
    }
#pragma unroll
    for (int x = 0; x < 2; ++x) {
      half2* v = x == 0 ? a : b;
      const half2 s0 = __hadd2(v[0], v[1]);
      const half2 d0 = __hsub2(v[0], v[1]);
      const half2 s1 = __hadd2(v[2], v[3]);
      const half2 d1 = __hsub2(v[2], v[3]);
      v[0] = __hmul2(__hadd2(s0, s1), rs2);
      v[1] = __hmul2(__hadd2(d0, d1), rs2);
      v[2] = __hmul2(__hsub2(s0, s1), rs2);
      v[3] = __hmul2(__hsub2(d0, d1), rs2);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = shuffle_had_h2x32(v[i], lane_id);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      half4 v;
      v.x = a[i];
      v.y = b[i];
      *reinterpret_cast<half4*>(stile + (((lane_id * 4) + i) * 64) + (qs * 2)) = v;
    }
  }
  __syncthreads();

  // Row Hadamard + suh/svh scale, stored back into stile at the same swizzled
  // slot (each warp owns 16 disjoint K-rows R, so there is no race).
  constexpr int kRowsPerWarp = 128 / (kReconThreads / 32);
  const half4 sv4 = reinterpret_cast<const half4*>(svh)[(nb * 32) + lane_id];
#pragma unroll
  for (int rr = 0; rr < kRowsPerWarp; ++rr) {
    const int R = (warp_id * kRowsPerWarp) + rr;
    const int base = (R * 64) + ((lane_id ^ ((R >> 2) & 31)) * 2);
    const half2 v01 = stile[base];
    const half2 v23 = stile[base + 1];
    const float v0 = __low2float(v01);
    const float v1 = __high2float(v01);
    const float v2 = __low2float(v23);
    const float v3 = __high2float(v23);
    const float s0 = v0 + v1;
    const float d0 = v0 - v1;
    const float s1 = v2 + v3;
    const float d1 = v2 - v3;
    half2 h01 = __hmul2(__floats2half2_rn(s0 + s1, d0 + d1), rs2);
    half2 h23 = __hmul2(__floats2half2_rn(s0 - s1, d0 - d1), rs2);
    h01 = shuffle_had_h2x32(h01, lane_id);
    h23 = shuffle_had_h2x32(h23, lane_id);
    const half2 su2 = __half2half2(suh[(kb * 128) + R]);
    stile[base] = __hmul2(__hmul2(h01, su2), sv4.x);
    stile[base + 1] = __hmul2(__hmul2(h23, su2), sv4.y);
  }
  __syncthreads();

  // Quantize each 32-K segment of every N row directly from stile into MXFP8:
  // 4 consecutive lanes (k_blk = 0..3) cover one N row's 128 K elements so
  // global code stores coalesce into 128-byte cache lines.
  const int k_blk = lane_id & 3;
  const int n_in_group = lane_id >> 2;
  const auto k_blocks_total = static_cast<std::uint64_t>(k_total / 32);
#pragma unroll
  for (int nn = 0; nn < 2; ++nn) {
    const int n_local = (warp_id * 16) + (nn * 8) + n_in_group;
    const int col_group = n_local >> 2;
    const int col_pair = (n_local >> 1) & 1;
    const int col_half = n_local & 1;

    float v[32];
    float amax = 0.0f;
#pragma unroll
    for (int r_off = 0; r_off < 32; ++r_off) {
      const int R = (k_blk * 32) + r_off;
      const half2 h2 = stile[(R * 64) + ((col_group ^ ((R >> 2) & 31)) * 2) + col_pair];
      const float val = col_half == 0 ? __low2float(h2) : __high2float(h2);
      v[r_off] = val;
      amax = fmaxf(amax, fabsf(val));
    }
    const std::uint32_t e = device::mxfp8::ScaleCode(amax);
    const float inverse = device::mxfp8::InverseScale(e);
    std::uint32_t packed[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      packed[j] = device::mxfp8::Pack4(v[(4 * j) + 0], v[(4 * j) + 1], v[(4 * j) + 2],
                                       v[(4 * j) + 3], inverse);
    }
    const int n_out = (nb * 128) + n_local;
    auto* out = reinterpret_cast<uint4*>(b_codes + (static_cast<std::size_t>(n_out) * k_total) +
                                         (kb * 128) + (k_blk * 32));
    out[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    out[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    b_scales[device::mxfp8::SfOffset(static_cast<std::uint64_t>(n_out),
                                     static_cast<std::uint64_t>((kb * 4) + k_blk),
                                     k_blocks_total)] = static_cast<std::uint8_t>(e);
  }
}

using ReconMxfp8KernelFn = void (*)(std::uint8_t*, std::uint8_t*, const std::uint16_t*, const half*,
                                    const half*, int, int, int);

ReconMxfp8KernelFn LookupReconMxfp8Kernel(format::Codebook codebook, int bits, bool half_bit) {
  if (half_bit) {
    if (codebook != format::Codebook::kMul1) return nullptr;
    switch (bits) {
      case 1:
        return reconstruct_had_mxfp8_kernel<1, 2, true>;
      case 2:
        return reconstruct_had_mxfp8_kernel<2, 2, true>;
      case 3:
        return reconstruct_had_mxfp8_kernel<3, 2, true>;
      default:
        return nullptr;
    }
  }
  const int cb = UpstreamCodebook(codebook);
  if (cb < 0 || cb > 2 || bits < 1 || bits > 8) return nullptr;
  static constexpr ReconMxfp8KernelFn kTable[3][8] = {
      {reconstruct_had_mxfp8_kernel<1, 0>, reconstruct_had_mxfp8_kernel<2, 0>,
       reconstruct_had_mxfp8_kernel<3, 0>, reconstruct_had_mxfp8_kernel<4, 0>,
       reconstruct_had_mxfp8_kernel<5, 0>, reconstruct_had_mxfp8_kernel<6, 0>,
       reconstruct_had_mxfp8_kernel<7, 0>, reconstruct_had_mxfp8_kernel<8, 0>},
      {reconstruct_had_mxfp8_kernel<1, 1>, reconstruct_had_mxfp8_kernel<2, 1>,
       reconstruct_had_mxfp8_kernel<3, 1>, reconstruct_had_mxfp8_kernel<4, 1>,
       reconstruct_had_mxfp8_kernel<5, 1>, reconstruct_had_mxfp8_kernel<6, 1>,
       reconstruct_had_mxfp8_kernel<7, 1>, reconstruct_had_mxfp8_kernel<8, 1>},
      {reconstruct_had_mxfp8_kernel<1, 2>, reconstruct_had_mxfp8_kernel<2, 2>,
       reconstruct_had_mxfp8_kernel<3, 2>, reconstruct_had_mxfp8_kernel<4, 2>,
       reconstruct_had_mxfp8_kernel<5, 2>, reconstruct_had_mxfp8_kernel<6, 2>,
       reconstruct_had_mxfp8_kernel<7, 2>, reconstruct_had_mxfp8_kernel<8, 2>},
  };
  return kTable[cb][bits - 1];
}

// NOLINTBEGIN(performance-no-int-to-ptr): device addresses.
template <typename T>
T* DevicePtr(std::uint64_t address) {
  return reinterpret_cast<T*>(address);
}
// NOLINTEND(performance-no-int-to-ptr)

}  // namespace

bool CompiledForBlockScaledMma(std::uint32_t arch) {
  return device::mxfp8::CompiledForDevice(arch);
}

bool DenseMxfp8Supported(std::uint32_t device_features, std::uint32_t arch) {
  constexpr std::uint32_t kRequired = execution::kHwFp8 | execution::kBlockScaledMma;
  if ((device_features & kRequired) != kRequired) return false;
  if (arch != 0U && !device::mxfp8::CompiledForDevice(arch)) return false;
  return device::mxfp8::Available();
}

std::uint64_t DenseMxfp8InputScratchBytes(int m, int k) {
  if (m <= 0 || k <= 0 || k % static_cast<int>(device::mxfp8::kBlock) != 0) return 0;
  return device::mxfp8::RowsLayout{.k = static_cast<std::uint64_t>(k),
                                   .rows = static_cast<std::uint64_t>(m)}
      .bytes();
}

std::uint64_t DenseMxfp8WeightScratchBytes(int columns, int k) {
  if (columns <= 0 || k <= 0 || k % static_cast<int>(device::mxfp8::kBlock) != 0) return 0;
  const std::uint64_t code_bytes =
      Round256(static_cast<std::uint64_t>(columns) * static_cast<std::uint64_t>(k));
  return code_bytes + device::mxfp8::SwizzledScaleBytes(static_cast<std::uint64_t>(columns),
                                                        static_cast<std::uint64_t>(k));
}

std::uint64_t DenseMxfp8WorkspaceBytes(int m, int n, int k, Output output, int sms, int device) {
  if (!device::mxfp8::Available() || m <= 0 || n <= 0 || k <= 0 || sms <= 0) return 0;
  const int slice_n = std::min(n, kReconstructSliceColumns);
  const device::mxfp8::Gemm gemm{
      .m = m,
      .n = slice_n,
      .k = k,
      .f16 = (output == Output::kF16),
      .ldd = n,
  };
  return static_cast<std::uint64_t>(device::mxfp8::Scratch(gemm, sms, device));
}

std::expected<void, KernelFailure> LaunchQuantizeInputMxfp8(void* stream, std::uint64_t x,
                                                            std::uint64_t x_mxfp8, int m, int k,
                                                            bool x_is_f32) {
  if (x == 0 || x_mxfp8 == 0 || x % 16 != 0 || x_mxfp8 % 256 != 0) {
    return Rejected("LaunchQuantizeInputMxfp8: null or unaligned input/scratch pointer");
  }
  if (m <= 0 || k <= 0 || k % kHadamardBlock != 0) {
    return Rejected("LaunchQuantizeInputMxfp8: invalid dimensions");
  }
  const device::mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(k),
                                         .rows = static_cast<std::uint64_t>(m)};
  const std::int64_t total_blocks =
      static_cast<std::int64_t>(device::mxfp8::PaddedRows(layout.rows)) * (k / 32);
  const std::int64_t total_threads = total_blocks * 8;
  const auto grid = static_cast<unsigned>((total_threads + kQuantThreads - 1) / kQuantThreads);
  auto* cuda_stream = static_cast<cudaStream_t>(stream);
  auto* codes = DevicePtr<std::uint8_t>(x_mxfp8 + layout.codes());
  auto* scales = DevicePtr<std::uint8_t>(x_mxfp8 + layout.scales());
  if (x_is_f32) {
    QuantizeInputMxfp8Kernel<float><<<grid, kQuantThreads, 0, cuda_stream>>>(
        DevicePtr<const float>(x), codes, scales, k, m, total_blocks);
  } else {
    QuantizeInputMxfp8Kernel<half><<<grid, kQuantThreads, 0, cuda_stream>>>(
        DevicePtr<const half>(x), codes, scales, k, m, total_blocks);
  }
  if (const cudaError_t error = cudaGetLastError(); error != cudaSuccess) {
    return Fault(std::string("LaunchQuantizeInputMxfp8 failed: ") + cudaGetErrorString(error));
  }
  return {};
}

std::expected<void, KernelFailure> LaunchGluToMxfp8(void* stream, std::uint64_t gate,
                                                    std::uint64_t up, std::uint64_t x_mxfp8, int m,
                                                    int k, bool inputs_are_f32,
                                                    Mxfp8GluKind glu_kind, float limit,
                                                    float alpha) {
  if (gate == 0 || up == 0 || x_mxfp8 == 0 || gate % 16 != 0 || up % 16 != 0 ||
      x_mxfp8 % 256 != 0) {
    return Rejected("LaunchGluToMxfp8: null or unaligned input/scratch pointer");
  }
  if (m <= 0 || k <= 0 || k % kHadamardBlock != 0 ||
      static_cast<std::uint64_t>(m) * static_cast<std::uint64_t>(k) >
          static_cast<std::uint64_t>(INT32_MAX)) {
    return Rejected("LaunchGluToMxfp8: invalid dimensions");
  }
  if ((glu_kind == Mxfp8GluKind::kSwiGluClamp || glu_kind == Mxfp8GluKind::kSwiGluOai) &&
      (!std::isfinite(limit) || limit < 0.0f)) {
    return Rejected("LaunchGluToMxfp8: clamped GLU requires finite non-negative limit");
  }
  if (glu_kind == Mxfp8GluKind::kSwiGluOai && !std::isfinite(alpha)) {
    return Rejected("LaunchGluToMxfp8: swiglu_oai requires finite alpha");
  }
  const device::mxfp8::RowsLayout layout{.k = static_cast<std::uint64_t>(k),
                                         .rows = static_cast<std::uint64_t>(m)};
  const std::int64_t total_blocks =
      static_cast<std::int64_t>(device::mxfp8::PaddedRows(layout.rows)) * (k / 32);
  const std::int64_t total_threads = total_blocks * 8;
  const auto grid = static_cast<unsigned>((total_threads + kQuantThreads - 1) / kQuantThreads);
  auto* cuda_stream = static_cast<cudaStream_t>(stream);
  auto* codes = DevicePtr<std::uint8_t>(x_mxfp8 + layout.codes());
  auto* scales = DevicePtr<std::uint8_t>(x_mxfp8 + layout.scales());
  const auto dispatch_kind = [&](auto type_tag) {
    using T = decltype(type_tag);
    const auto* g_ptr = DevicePtr<const T>(gate);
    const auto* u_ptr = DevicePtr<const T>(up);
    switch (glu_kind) {
      case Mxfp8GluKind::kSwiGluClamp:
        GluToMxfp8Kernel<T, Mxfp8GluKind::kSwiGluClamp><<<grid, kQuantThreads, 0, cuda_stream>>>(
            g_ptr, u_ptr, codes, scales, k, m, total_blocks, limit, alpha);
        break;
      case Mxfp8GluKind::kSwiGluOai:
        GluToMxfp8Kernel<T, Mxfp8GluKind::kSwiGluOai><<<grid, kQuantThreads, 0, cuda_stream>>>(
            g_ptr, u_ptr, codes, scales, k, m, total_blocks, limit, alpha);
        break;
      case Mxfp8GluKind::kSwiGlu:
        GluToMxfp8Kernel<T, Mxfp8GluKind::kSwiGlu><<<grid, kQuantThreads, 0, cuda_stream>>>(
            g_ptr, u_ptr, codes, scales, k, m, total_blocks, limit, alpha);
        break;
    }
  };
  if (inputs_are_f32) {
    dispatch_kind(float{});
  } else {
    dispatch_kind(half{});
  }
  if (const cudaError_t error = cudaGetLastError(); error != cudaSuccess) {
    return Fault(std::string("LaunchGluToMxfp8 failed: ") + cudaGetErrorString(error));
  }
  return {};
}

std::expected<void, KernelFailure> LaunchReconstructHadMxfp8(void* stream, const Weights& weights,
                                                             std::uint64_t w_mxfp8, int column,
                                                             int columns) {
  if (auto checked = CheckWeights(weights); !checked) {
    return checked;
  }
  if (w_mxfp8 == 0 || w_mxfp8 % 256 != 0) {
    return Rejected("LaunchReconstructHadMxfp8: weight scratch must be 256-byte aligned");
  }
  if (column < 0 || columns <= 0 || column % kHadamardBlock != 0 || columns % kHadamardBlock != 0 ||
      column + columns > weights.n) {
    return Rejected("LaunchReconstructHadMxfp8: invalid column slice");
  }
  const ReconMxfp8KernelFn kernel =
      LookupReconMxfp8Kernel(weights.codebook, weights.bits, weights.half_bit);
  if (kernel == nullptr) {
    return Rejected("LaunchReconstructHadMxfp8: unsupported EXL3 codebook/bitrate");
  }
  const std::uint64_t code_bytes =
      Round256(static_cast<std::uint64_t>(columns) * static_cast<std::uint64_t>(weights.k));
  auto* b_codes = DevicePtr<std::uint8_t>(w_mxfp8);
  auto* b_scales = DevicePtr<std::uint8_t>(w_mxfp8 + code_bytes);
  const auto* g_packed = DevicePtr<const std::uint16_t>(weights.trellis);
  const auto* suh = DevicePtr<const half>(weights.suh);
  const auto* svh = DevicePtr<const half>(weights.svh) + column;
  const dim3 grid(static_cast<unsigned>(columns / kHadamardBlock),
                  static_cast<unsigned>(weights.k / kHadamardBlock));
  kernel<<<grid, kReconThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      b_codes, b_scales, g_packed, suh, svh, weights.n / 16, column / 16, weights.k);
  if (const cudaError_t error = cudaGetLastError(); error != cudaSuccess) {
    return Fault(std::string("LaunchReconstructHadMxfp8 failed: ") + cudaGetErrorString(error));
  }
  return {};
}

std::expected<void, KernelFailure> CheckDenseMxfp8(const DenseMxfp8Operands& o) {
  if (auto checked = CheckWeights(o.weights); !checked) {
    return checked;
  }
  if (o.m < 1 || o.m > kMaxRows) {
    return Rejected(std::format("CheckDenseMxfp8: {} rows; expected 1 to {}", o.m, kMaxRows));
  }
  const auto m = static_cast<std::uint64_t>(o.m);
  const auto k = static_cast<std::uint64_t>(o.weights.k);
  const auto n = static_cast<std::uint64_t>(o.weights.n);
  if (m * k > static_cast<std::uint64_t>(INT32_MAX) ||
      m * n > static_cast<std::uint64_t>(INT32_MAX)) {
    return Rejected("CheckDenseMxfp8: operand extents overflow int32 indexing");
  }
  struct Range {
    const char* name;
    std::uint64_t base;
    std::uint64_t bytes;
  };
  const auto check_range = [](const Range& r,
                              std::uint64_t align) -> std::expected<void, KernelFailure> {
    if (r.base == 0) {
      return Rejected(std::format("CheckDenseMxfp8: {} is null", r.name));
    }
    if (r.base % align != 0) {
      return Rejected(std::format("CheckDenseMxfp8: {} at {:#x} is not {}-byte aligned", r.name,
                                  r.base, align));
    }
    if (r.base + r.bytes < r.base) {
      return Rejected(std::format("CheckDenseMxfp8: {} wraps the address space", r.name));
    }
    return {};
  };
  const auto overlap = [](const Range& a, const Range& b) {
    return a.bytes > 0 && b.bytes > 0 && a.base < b.base + b.bytes && b.base < a.base + a.bytes;
  };
  const auto disjoint =
      [&](const Range& written,
          std::initializer_list<Range> others) -> std::expected<void, KernelFailure> {
    for (const Range& other : others) {
      if (overlap(written, other)) {
        return Rejected(std::format("CheckDenseMxfp8: {} overlaps {}", written.name, other.name));
      }
    }
    return {};
  };

  const int slice_n = std::min(o.weights.n, kReconstructSliceColumns);
  const Range x_range{"x", o.x, o.x_already_quantized ? 0ULL : m * k * (o.x_is_f32 ? 4ULL : 2ULL)};
  const Range x_mxfp8{"x_mxfp8", o.x_mxfp8, DenseMxfp8InputScratchBytes(o.m, o.weights.k)};
  const Range w_mxfp8{"w_mxfp8", o.w_mxfp8, DenseMxfp8WeightScratchBytes(slice_n, o.weights.k)};
  const Range y_range{"y", o.y, m * n * static_cast<std::uint64_t>(OutputBytes(o.output))};
  const Range ws_range{"workspace", o.workspace, o.workspace_bytes};
  const Range trellis{"the trellis", o.weights.trellis, TrellisBytes(o.weights)};
  const Range suh{"suh", o.weights.suh, k * 2ULL};
  const Range svh{"svh", o.weights.svh, n * 2ULL};

  if (!o.x_already_quantized) {
    if (auto ok = check_range(x_range, 16); !ok) return ok;
  }
  if (auto ok = check_range(x_mxfp8, 256); !ok) return ok;
  if (auto ok = check_range(w_mxfp8, 256); !ok) return ok;
  if (auto ok = check_range(y_range, 16); !ok) return ok;
  if (o.workspace_bytes > 0) {
    if (auto ok = check_range(ws_range, 256); !ok) return ok;
  }
  if (auto ok = disjoint(x_mxfp8, {w_mxfp8, ws_range, x_range, y_range, trellis, suh, svh}); !ok) {
    return ok;
  }
  if (auto ok = disjoint(w_mxfp8, {ws_range, x_range, y_range, trellis, suh, svh}); !ok) {
    return ok;
  }
  if (o.workspace_bytes > 0) {
    if (auto ok = disjoint(ws_range, {x_range, y_range, trellis, suh, svh}); !ok) {
      return ok;
    }
  }
  return disjoint(y_range, {x_range, trellis, suh, svh});
}

std::expected<void, KernelFailure> LaunchDenseMxfp8(void* stream, int device, int sms,
                                                    std::uint32_t device_features,
                                                    const DenseMxfp8Operands& o) {
  if (!DenseMxfp8Supported(device_features)) {
    return Rejected("LaunchDenseMxfp8: device lacks HW FP8 / block-scaled MMA or MXFP8 kernels");
  }
  if (sms <= 0) {
    return Rejected("LaunchDenseMxfp8: invalid sm count");
  }
  if (auto checked = CheckDenseMxfp8(o); !checked) {
    return checked;
  }
  const std::vector<int> slices = ReconstructSlices(o.weights.n);
  const std::uint64_t needed_ws =
      DenseMxfp8WorkspaceBytes(o.m, o.weights.n, o.weights.k, o.output, sms, device);
  if (needed_ws > o.workspace_bytes ||
      (needed_ws > 0 && (o.workspace == 0 || o.workspace % 256 != 0))) {
    return Rejected(
        std::format("LaunchDenseMxfp8: workspace {} < required {}", o.workspace_bytes, needed_ws));
  }

  if (!o.x_already_quantized) {
    if (auto q = LaunchQuantizeInputMxfp8(stream, o.x, o.x_mxfp8, o.m, o.weights.k, o.x_is_f32);
        !q) {
      return q;
    }
  }

  const device::mxfp8::RowsLayout a_layout{.k = static_cast<std::uint64_t>(o.weights.k),
                                           .rows = static_cast<std::uint64_t>(o.m)};
  const auto out_bytes = static_cast<std::uint64_t>(OutputBytes(o.output));
  int column = 0;
  for (const int columns : slices) {
    if (auto recon = LaunchReconstructHadMxfp8(stream, o.weights, o.w_mxfp8, column, columns);
        !recon) {
      return Fault(recon.error().detail);
    }
    const std::uint64_t b_code_bytes =
        Round256(static_cast<std::uint64_t>(columns) * static_cast<std::uint64_t>(o.weights.k));
    const device::mxfp8::Gemm gemm{
        .m = o.m,
        .n = columns,
        .k = o.weights.k,
        .a = DevicePtr<const void>(o.x_mxfp8 + a_layout.codes()),
        .a_scales = DevicePtr<const void>(o.x_mxfp8 + a_layout.scales()),
        .b = DevicePtr<const void>(o.w_mxfp8),
        .b_scales = DevicePtr<const void>(o.w_mxfp8 + b_code_bytes),
        .d = DevicePtr<void>(o.y + (static_cast<std::uint64_t>(column) * out_bytes)),
        .scratch = DevicePtr<void>(o.workspace),
        .f16 = (o.output == Output::kF16),
        .ldd = o.weights.n,
    };
    const int status = device::mxfp8::Run(gemm, sms, stream, device);
    if (status != 0) {
      return Fault(std::format("LaunchDenseMxfp8: mxfp8::Run failed with status {}", status));
    }
    column += columns;
  }
  return {};
}

}  // namespace llmp::kernels::exl3
