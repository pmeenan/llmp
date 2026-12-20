// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Tensor-Core warp-grouped split-KV absorbed MLA kernel for D=576/512,
// NoPE D=512/512, and D=320/256 (F16 and split-precision FP8 KV).
//
// Each CTA processes one (row r, head_group g, kv_split s) over a chunk of KV cells:
//   - Double-buffered 16-cell F16 KV tiles loaded into shared memory via 16-byte
//     cp.async.cg.shared.global (36.5 KiB SMEM for D=576, 20.5 KiB for D=320).
//   - Masked-out cells (mask == -inf) are zero-filled in SMEM via cp.async src-size=0
//     (zero global memory traffic), and all-masked 16-cell tiles are skipped entirely.
//   - Each 16-head group uses 4 warps (128 threads):
//       * Q·K^T splits D_k evenly across the 4 warps (144 dims/warp for D=576, 80 for D=320)
//         using mma.sync.aligned.m16n8k16 (FP16 inputs, FP32 accumulate), then sums the 4
//         partial [16, 16] score tiles in SMEM.
//       * Online softmax runs purely in registers with 2 warp shuffles per head.
//       * P·V runs directly from register P fragments against the same SMEM KV tile using
//         mma.sync.aligned.m16n8k16, with each warp owning 1/4 of D_v (128 cols for D=512,
//         64 for D=256).
//   - For H=20 (GLM-4.7-Flash) and H=32 (Mistral Small 4), kGroups=2 (8 warps = 256 threads)
//     processes ALL active heads in ONE CTA from ONE shared SMEM KV tile (1x KV reads vs
//     upstream fattn_mma_mla's 2x KV reads for H=20). For H>=48 (DeepSeek-V4 H=128),
//     kGroups=4 (16 warps = 512 threads, 64 heads/CTA) cuts KV DRAM reads by 2x (2 CTAs/split
//     instead of 4) while keeping the same 36.5 KiB F16 / 21.0 KiB FP8 KV tile in SMEM.
//   - Clean PDL ordering (ggml_cuda_pdl_sync at entry, ggml_cuda_pdl_lc at exit, 0 pdl_audit
//     findings).

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <limits>
#include <mutex>
#include <string>
#include <type_traits>

#include "base/bytes.h"
#include "common.cuh"
#include "execution/registry.h"
#include "kernels/ggml/fa2_prefill.h"
#include "kernels/ggml/fattn_mla_decode.h"
#include "kernels/ggml/kv_fp8.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/validate_ext.h"
#include "kernels/ggml/validate_util.h"
#include "providers/device_runtime.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kTileKv = 16;
constexpr int kMinCellsPerSplit = 64;
constexpr int kMaxSplits = 48;
constexpr std::uint64_t kAlign = 256;
constexpr float kLog2E = 1.4426950408889634074f;

std::uint64_t RoundUp(std::uint64_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

std::size_t QueryL2CacheBytes(int device) {
  static std::array<std::once_flag, GGML_CUDA_MAX_DEVICES> once;
  static std::array<std::size_t, GGML_CUDA_MAX_DEVICES> cached{};
  if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return 0U;
  std::call_once(once[static_cast<std::size_t>(device)], [device] {
    const auto facts = providers::QueryDeviceFacts(device);
    cached[static_cast<std::size_t>(device)] =
        facts ? static_cast<std::size_t>(facts->l2_cache_bytes) : 0U;
  });
  return cached[static_cast<std::size_t>(device)];
}

__device__ __forceinline__ void CpAsync16Pred(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
  const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr), "l"(gmem_ptr),
               "r"(src_bytes));
}

__device__ __forceinline__ void CpAsyncCommit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int kPending>
__device__ __forceinline__ void CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
}

__device__ __forceinline__ void Ldsm4(std::uint32_t (&r)[4], const void* p) {
  const auto smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr));
}

__device__ __forceinline__ void Ldsm4T(std::uint32_t (&r)[4], const void* p) {
  const auto smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr));
}

__device__ __forceinline__ void MmaM16N8K16(float& d0, float& d1, float& d2, float& d3,
                                            std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                                            std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint32_t PackHalf2(half2 h) {
  std::uint32_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

struct MlaSplitArgs {
  const char* q;
  const char* k;
  const char* mask;
  void* dst;
  float* partial_o;
  float2* partial_ml;
  std::size_t q_nb1;     // row stride (bytes)
  std::size_t q_nb2;     // head stride (bytes)
  std::size_t k_nb1;     // cell stride (bytes)
  std::size_t mask_nb1;  // row stride (bytes)
  int n_heads;
  int n_rows;
  int n_kv;
  int splits;
  int cells_per_split;
  float scale;
};

struct MlaCombineArgs {
  const float* partial_o;
  const float2* partial_ml;
  void* dst;
  int n_heads;
  int n_rows;
  int splits;
};

constexpr int kMaxMlaOwners = 4;

struct MlaOwnerDesc {
  const char* k;
  const char* mask;
  std::size_t k_nb1;
  std::size_t mask_nb1;
  int n_kv;
  int splits;
  int cells_per_split;
  std::uint32_t partial_slot_offset;
};

struct MlaOwnerSplitArgs {
  const char* q;
  void* dst;
  float* partial_o;
  float2* partial_ml;
  std::size_t q_nb1;  // local row stride within owner (bytes)
  std::size_t q_nb2;  // head stride (bytes)
  std::size_t q_nb3;  // owner stride (bytes)
  int n_heads;
  int rows_per_owner;
  int n_owners;
  float scale;
  MlaOwnerDesc owners[kMaxMlaOwners];
};

struct MlaOwnerCombineArgs {
  const float* partial_o;
  const float2* partial_ml;
  void* dst;
  int n_heads;
  int rows_per_owner;
  int splits[kMaxMlaOwners];
  std::uint32_t partial_slot_offset[kMaxMlaOwners];
};

template <int kDk, int kDv, bool kFp8>
__host__ __device__ constexpr int MlaDkPad() {
  constexpr int kRope = kDk - kDv;
  constexpr int kFp8CellBytes = ((kDv + (2 * kRope) + (4 * (kDv / 128)) + 15) / 16) * 16;
  return kFp8 ? (kFp8CellBytes + 16) : (kDk + 8);
}

template <int kDk, int kDv, int kGroups, bool kFp8, bool kCompact = false>
struct MlaSplitSmem {
  using KvElem = std::conditional_t<kFp8, std::uint8_t, half>;
  alignas(16) KvElem kv[2][kTileKv][MlaDkPad<kDk, kDv, kFp8>()];
  float scores[kGroups][4][16][16];
  std::uint16_t compact_cells[kCompact ? 1024 : 1];
  half compact_mask[kCompact ? 1024 : 1];
  int warp_cnt[kCompact ? (kGroups * 4) : 1];
};

template <int kDk, int kDv, int kGroups, bool kFp8, typename ArgsT = MlaSplitArgs,
          bool kCompact = false, bool kOutF16 = false>
__global__ void __launch_bounds__(kGroups * 128, kGroups >= 4 ? 1 : 2)
    MlaMmaSplitKernel(const __grid_constant__ ArgsT args) {
  ggml_cuda_pdl_sync();

  using KvElem = std::conditional_t<kFp8, std::uint8_t, half>;
  constexpr int kWarpsPerGroup = 4;
  constexpr int kThreads = kGroups * kWarpsPerGroup * 32;
  constexpr int kHeadsPerCta = kGroups * 16;
  constexpr int kRope = kDk - kDv;
  constexpr int kFp8CellBytes = ((kDv + (2 * kRope) + (4 * (kDv / 128)) + 15) / 16) * 16;
  constexpr int kDkPerWarp = kDk / kWarpsPerGroup;  // 144 for 576, 80 for 320
  constexpr int kKSteps = kDkPerWarp / 16;          // 9 for 576, 5 for 320
  constexpr int kDvPerWarp = kDv / kWarpsPerGroup;  // 128 for 512, 64 for 256
  constexpr int kDvTiles = kDvPerWarp / 8;          // 16 for 512, 8 for 256
  constexpr int kElemsPerChunk = kFp8 ? 16 : 8;     // 16 bytes per cp.async chunk
  constexpr int kChunksPerCell = kFp8 ? (kFp8CellBytes / 16) : (kDk / 8);  // F16: 72/40, FP8: 41/25
  constexpr int kTileChunks = kTileKv * kChunksPerCell;
  constexpr int kScaleByteOff = kDv + (2 * kRope);  // 640 for 576/512, 384 for 320/256

  const int split_id = static_cast<int>(blockIdx.x);
  const int cta_group = static_cast<int>(blockIdx.y);
  const int row = static_cast<int>(blockIdx.z);

  const char* k_ptr = nullptr;
  const char* mask_ptr = nullptr;
  const char* q_row_base = nullptr;
  std::size_t k_nb1 = 0;
  int n_kv = 0;
  int splits = 0;
  int cells_per_split = 0;
  std::size_t partial_row_base_slot = 0;

  if constexpr (std::is_same_v<ArgsT, MlaOwnerSplitArgs>) {
    const int owner = row / args.rows_per_owner;
    const int local_row = row - owner * args.rows_per_owner;
    const MlaOwnerDesc& od = args.owners[owner];
    if (split_id >= od.splits) {
      ggml_cuda_pdl_lc();
      return;
    }
    k_ptr = od.k;
    mask_ptr = od.mask + static_cast<std::size_t>(local_row) * od.mask_nb1;
    q_row_base = args.q + static_cast<std::size_t>(owner) * args.q_nb3 +
                 static_cast<std::size_t>(local_row) * args.q_nb1;
    k_nb1 = od.k_nb1;
    n_kv = od.n_kv;
    splits = od.splits;
    cells_per_split = od.cells_per_split;
    partial_row_base_slot = static_cast<std::size_t>(od.partial_slot_offset) +
                            static_cast<std::size_t>(local_row) *
                                static_cast<std::size_t>(args.n_heads) *
                                static_cast<std::size_t>(splits);
  } else {
    k_ptr = args.k;
    mask_ptr = args.mask + static_cast<std::size_t>(row) * args.mask_nb1;
    q_row_base = args.q + static_cast<std::size_t>(row) * args.q_nb1;
    k_nb1 = args.k_nb1;
    n_kv = args.n_kv;
    splits = args.splits;
    cells_per_split = args.cells_per_split;
    partial_row_base_slot = static_cast<std::size_t>(row) * static_cast<std::size_t>(args.n_heads) *
                            static_cast<std::size_t>(splits);
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int grp = warp_id >> 2;      // 0 .. kGroups - 1
  const int w_in_grp = warp_id & 3;  // 0 .. 3
  const int gid = lane >> 2;         // 0 .. 7 (MMA row group)
  const int tig = lane & 3;          // 0 .. 3 (MMA lane in group)

  const int kv_start = split_id * cells_per_split;
  const int kv_end = static_cast<int>(
      min(static_cast<std::int64_t>(kv_start) + cells_per_split, static_cast<std::int64_t>(n_kv)));

  const int h_base = cta_group * kHeadsPerCta + grp * 16;
  const int h0 = h_base + gid;
  const int h1 = h_base + gid + 8;
  const int k_warp_base = w_in_grp * kDkPerWarp;
  const int dv_warp_base = w_in_grp * kDvPerWarp;

  // Load this warp's Q slice [16 heads, kDkPerWarp] into MMA A-fragments (F16, pre-scaled by
  // scale * log2(e) for single-instruction exp2f online softmax).
  const float q_scale = args.scale * kLog2E;
  std::uint32_t q_frag[kKSteps][4];
  const float* q0_ptr =
      h0 < args.n_heads ? reinterpret_cast<const float*>(q_row_base + h0 * args.q_nb2) : nullptr;
  const float* q1_ptr =
      h1 < args.n_heads ? reinterpret_cast<const float*>(q_row_base + h1 * args.q_nb2) : nullptr;

  const bool q0_vec2 = q0_ptr != nullptr && (reinterpret_cast<std::uintptr_t>(q0_ptr) & 7U) == 0U;
  const bool q1_vec2 = q1_ptr != nullptr && (reinterpret_cast<std::uintptr_t>(q1_ptr) & 7U) == 0U;
  const float2* q0_v2 = q0_vec2 ? reinterpret_cast<const float2*>(q0_ptr) : nullptr;
  const float2* q1_v2 = q1_vec2 ? reinterpret_cast<const float2*>(q1_ptr) : nullptr;

#pragma unroll
  for (int ks = 0; ks < kKSteps; ++ks) {
    const int k0 = k_warp_base + ks * 16 + 2 * tig;
    const int k1 = k0 + 8;
    if (q0_v2 != nullptr) {
      const float2 a0 = q0_v2[k0 >> 1];
      const float2 a1 = q0_v2[k1 >> 1];
      q_frag[ks][0] = PackHalf2(__floats2half2_rn(a0.x * q_scale, a0.y * q_scale));
      q_frag[ks][2] = PackHalf2(__floats2half2_rn(a1.x * q_scale, a1.y * q_scale));
    } else if (q0_ptr != nullptr) {
      q_frag[ks][0] = PackHalf2(__floats2half2_rn(q0_ptr[k0] * q_scale, q0_ptr[k0 + 1] * q_scale));
      q_frag[ks][2] = PackHalf2(__floats2half2_rn(q0_ptr[k1] * q_scale, q0_ptr[k1 + 1] * q_scale));
    } else {
      q_frag[ks][0] = 0U;
      q_frag[ks][2] = 0U;
    }
    if (q1_v2 != nullptr) {
      const float2 b0 = q1_v2[k0 >> 1];
      const float2 b1 = q1_v2[k1 >> 1];
      q_frag[ks][1] = PackHalf2(__floats2half2_rn(b0.x * q_scale, b0.y * q_scale));
      q_frag[ks][3] = PackHalf2(__floats2half2_rn(b1.x * q_scale, b1.y * q_scale));
    } else if (q1_ptr != nullptr) {
      q_frag[ks][1] = PackHalf2(__floats2half2_rn(q1_ptr[k0] * q_scale, q1_ptr[k0 + 1] * q_scale));
      q_frag[ks][3] = PackHalf2(__floats2half2_rn(q1_ptr[k1] * q_scale, q1_ptr[k1 + 1] * q_scale));
    } else {
      q_frag[ks][1] = 0U;
      q_frag[ks][3] = 0U;
    }
  }

  float o_acc[kDvTiles][4];
#pragma unroll
  for (int dt = 0; dt < kDvTiles; ++dt) {
    o_acc[dt][0] = 0.0f;
    o_acc[dt][1] = 0.0f;
    o_acc[dt][2] = 0.0f;
    o_acc[dt][3] = 0.0f;
  }
  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float l0 = 0.0f;
  float l1 = 0.0f;

  extern __shared__ float4 dyn_smem[];
  auto& smem = *reinterpret_cast<MlaSplitSmem<kDk, kDv, kGroups, kFp8, kCompact>*>(dyn_smem);
  auto& s_kv = smem.kv;
  auto& s_scores = smem.scores;
  __shared__ float s_mask[2][kTileKv];

  const auto* mask_row = reinterpret_cast<const half*>(mask_ptr);

  const auto compute_tile = [&](int stage) __attribute__((always_inline)) {
    // 1. Q·K^T partial dot product over this warp's kDkPerWarp slice.
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;  // kv 0..7
    float s02 = 0.0f, s03 = 0.0f, s12 = 0.0f, s13 = 0.0f;  // kv 8..15
    if constexpr (kFp8) {
      const auto load_k_pair = [&](int r, int k) -> std::uint32_t {
        if (k < kDv) {
          const std::uint16_t raw = *reinterpret_cast<const std::uint16_t*>(&s_kv[stage][r][k]);
          const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
          if constexpr (kDk == 512 && kDv == 512) {
            // Deferred per-cell block scale multiplication happens once in FP32 after the K loop.
            std::uint32_t out;
            std::memcpy(&out, &h, sizeof(out));
            return out;
          } else {
            const float sc =
                *reinterpret_cast<const float*>(&s_kv[stage][r][kScaleByteOff + (4 * (k >> 7))]);
            const float2 f = __half22float2(*reinterpret_cast<const half2*>(&h));
            return PackHalf2(__floats2half2_rn(f.x * sc, f.y * sc));
          }
        }
        const int rope_off = kDv + (2 * (k - kDv));
        return PackHalf2(*reinterpret_cast<const half2*>(&s_kv[stage][r][rope_off]));
      };
#pragma unroll
      for (int ks = 0; ks < kKSteps; ++ks) {
        const int k0 = k_warp_base + ks * 16 + 2 * tig;
        const int k1 = k0 + 8;
        const std::uint32_t b0_lo = load_k_pair(gid, k0);
        const std::uint32_t b1_lo = load_k_pair(gid, k1);
        MmaM16N8K16(s00, s01, s10, s11, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                    b0_lo, b1_lo);
        const std::uint32_t b0_hi = load_k_pair(gid + 8, k0);
        const std::uint32_t b1_hi = load_k_pair(gid + 8, k1);
        MmaM16N8K16(s02, s03, s12, s13, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                    b0_hi, b1_hi);
      }
    } else {
      const int k_smem_row = (lane & 7) + ((lane >> 4) * 8);
      const int k_smem_col_off = ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int ks = 0; ks < kKSteps; ++ks) {
        std::uint32_t b[4];
        Ldsm4(b, &s_kv[stage][k_smem_row][k_warp_base + (ks * 16) + k_smem_col_off]);
        MmaM16N8K16(s00, s01, s10, s11, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                    b[0], b[1]);
        MmaM16N8K16(s02, s03, s12, s13, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                    b[2], b[3]);
      }
    }

    const int c0 = 2 * tig;
    const int c1 = 2 * tig + 1;
    const int c2 = 8 + 2 * tig;
    const int c3 = 8 + 2 * tig + 1;

    float vsc0 = 1.0f, vsc1 = 1.0f, vsc2 = 1.0f, vsc3 = 1.0f;
    if constexpr (kFp8) {
      constexpr int kVBlkShift = (kDv == 512) ? 0 : 1;
      const int sc_off = kScaleByteOff + (4 * (w_in_grp >> kVBlkShift));
      vsc0 = *reinterpret_cast<const float*>(&s_kv[stage][c0][sc_off]);
      vsc1 = *reinterpret_cast<const float*>(&s_kv[stage][c1][sc_off]);
      vsc2 = *reinterpret_cast<const float*>(&s_kv[stage][c2][sc_off]);
      vsc3 = *reinterpret_cast<const float*>(&s_kv[stage][c3][sc_off]);
      if constexpr (kDk == 512 && kDv == 512) {
        s00 *= vsc0;
        s10 *= vsc0;
        s01 *= vsc1;
        s11 *= vsc1;
        s02 *= vsc2;
        s12 *= vsc2;
        s03 *= vsc3;
        s13 *= vsc3;
      }
    }

    // Write partial scores to SMEM and reduce across the 4 warps in this head group.
    // Swizzled power-of-2 indexing (row = c ^ ((c & 4) >> 2), col = g ^ ((c & 2) << 2))
    // is bijective on 16x16 with zero SMEM bank conflicts and zero extra SMEM.
    const auto score_slot = [&](int w, int c, int g) -> float& {
      return s_scores[grp][w][c ^ ((c & 4) >> 2)][g ^ ((c & 2) << 2)];
    };
    score_slot(w_in_grp, c0, gid) = s00;
    score_slot(w_in_grp, c1, gid) = s01;
    score_slot(w_in_grp, c0, gid + 8) = s10;
    score_slot(w_in_grp, c1, gid + 8) = s11;
    score_slot(w_in_grp, c2, gid) = s02;
    score_slot(w_in_grp, c3, gid) = s03;
    score_slot(w_in_grp, c2, gid + 8) = s12;
    score_slot(w_in_grp, c3, gid + 8) = s13;
    __syncthreads();

    const float b0 = s_mask[stage][c0];
    const float b1 = s_mask[stage][c1];
    const float b2 = s_mask[stage][c2];
    const float b3 = s_mask[stage][c3];

    float qk00 = score_slot(0, c0, gid) + score_slot(1, c0, gid) + score_slot(2, c0, gid) +
                 score_slot(3, c0, gid) + b0;
    float qk01 = score_slot(0, c1, gid) + score_slot(1, c1, gid) + score_slot(2, c1, gid) +
                 score_slot(3, c1, gid) + b1;
    float qk02 = score_slot(0, c2, gid) + score_slot(1, c2, gid) + score_slot(2, c2, gid) +
                 score_slot(3, c2, gid) + b2;
    float qk03 = score_slot(0, c3, gid) + score_slot(1, c3, gid) + score_slot(2, c3, gid) +
                 score_slot(3, c3, gid) + b3;

    float qk10 = score_slot(0, c0, gid + 8) + score_slot(1, c0, gid + 8) +
                 score_slot(2, c0, gid + 8) + score_slot(3, c0, gid + 8) + b0;
    float qk11 = score_slot(0, c1, gid + 8) + score_slot(1, c1, gid + 8) +
                 score_slot(2, c1, gid + 8) + score_slot(3, c1, gid + 8) + b1;
    float qk12 = score_slot(0, c2, gid + 8) + score_slot(1, c2, gid + 8) +
                 score_slot(2, c2, gid + 8) + score_slot(3, c2, gid + 8) + b2;
    float qk13 = score_slot(0, c3, gid + 8) + score_slot(1, c3, gid + 8) +
                 score_slot(2, c3, gid + 8) + score_slot(3, c3, gid + 8) + b3;

    // 2. Online softmax over the 16 KV cells (2 butterfly shuffles within each 4-lane group).
    float tm0 = fmaxf(fmaxf(qk00, qk01), fmaxf(qk02, qk03));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));

    float tm1 = fmaxf(fmaxf(qk10, qk11), fmaxf(qk12, qk13));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

    const float m0_new = fmaxf(m0, tm0);
    const float m1_new = fmaxf(m1, tm1);
    const float alpha0 = (m0_new > -INFINITY) ? exp2f(m0 - m0_new) : 0.0f;
    const float alpha1 = (m1_new > -INFINITY) ? exp2f(m1 - m1_new) : 0.0f;

    const float p00 = (m0_new > -INFINITY) ? exp2f(qk00 - m0_new) : 0.0f;
    const float p01 = (m0_new > -INFINITY) ? exp2f(qk01 - m0_new) : 0.0f;
    const float p02 = (m0_new > -INFINITY) ? exp2f(qk02 - m0_new) : 0.0f;
    const float p03 = (m0_new > -INFINITY) ? exp2f(qk03 - m0_new) : 0.0f;

    const float p10 = (m1_new > -INFINITY) ? exp2f(qk10 - m1_new) : 0.0f;
    const float p11 = (m1_new > -INFINITY) ? exp2f(qk11 - m1_new) : 0.0f;
    const float p12 = (m1_new > -INFINITY) ? exp2f(qk12 - m1_new) : 0.0f;
    const float p13 = (m1_new > -INFINITY) ? exp2f(qk13 - m1_new) : 0.0f;

    float ps0 = (p00 + p01) + (p02 + p03);
    ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
    ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);

    float ps1 = (p10 + p11) + (p12 + p13);
    ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
    ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);

    l0 = l0 * alpha0 + ps0;
    l1 = l1 * alpha1 + ps1;
    m0 = m0_new;
    m1 = m1_new;

    const std::uint32_t pa0 = PackHalf2(__floats2half2_rn(p00 * vsc0, p01 * vsc1));
    const std::uint32_t pa1 = PackHalf2(__floats2half2_rn(p10 * vsc0, p11 * vsc1));
    const std::uint32_t pa2 = PackHalf2(__floats2half2_rn(p02 * vsc2, p03 * vsc3));
    const std::uint32_t pa3 = PackHalf2(__floats2half2_rn(p12 * vsc2, p13 * vsc3));

    if constexpr (kFp8) {
      const auto load_v_pair = [&](int r0, int r1, int d) -> std::uint32_t {
        const std::uint16_t raw = static_cast<std::uint16_t>(s_kv[stage][r0][d]) |
                                  (static_cast<std::uint16_t>(s_kv[stage][r1][d]) << 8U);
        const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
        return PackHalf2(*reinterpret_cast<const half2*>(&h));
      };
#pragma unroll
      for (int dt = 0; dt < kDvTiles; ++dt) {
        o_acc[dt][0] *= alpha0;
        o_acc[dt][1] *= alpha0;
        o_acc[dt][2] *= alpha1;
        o_acc[dt][3] *= alpha1;
        const int d = dv_warp_base + dt * 8 + gid;
        const std::uint32_t vb0 = load_v_pair(c0, c1, d);
        const std::uint32_t vb1 = load_v_pair(c2, c3, d);
        MmaM16N8K16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3], pa0, pa1, pa2, pa3, vb0,
                    vb1);
      }
    } else {
      static_assert((kDvTiles % 2) == 0);
      const int v_smem_row = lane & 15;
      const int v_smem_col_off = (lane >> 4) * 8;
#pragma unroll
      for (int dp = 0; dp < (kDvTiles / 2); ++dp) {
        const int dt0 = dp * 2;
        const int dt1 = dt0 + 1;
        o_acc[dt0][0] *= alpha0;
        o_acc[dt0][1] *= alpha0;
        o_acc[dt0][2] *= alpha1;
        o_acc[dt0][3] *= alpha1;
        o_acc[dt1][0] *= alpha0;
        o_acc[dt1][1] *= alpha0;
        o_acc[dt1][2] *= alpha1;
        o_acc[dt1][3] *= alpha1;
        std::uint32_t vb[4];
        Ldsm4T(vb, &s_kv[stage][v_smem_row][dv_warp_base + (dp * 16) + v_smem_col_off]);
        MmaM16N8K16(o_acc[dt0][0], o_acc[dt0][1], o_acc[dt0][2], o_acc[dt0][3], pa0, pa1, pa2, pa3,
                    vb[0], vb[1]);
        MmaM16N8K16(o_acc[dt1][0], o_acc[dt1][1], o_acc[dt1][2], o_acc[dt1][3], pa0, pa1, pa2, pa3,
                    vb[2], vb[3]);
      }
    }
  };

  if constexpr (kCompact) {
    constexpr int kWin = 1024;
    constexpr int kNumWarps = kThreads / 32;
    for (int win = kv_start; win < kv_end; win += kWin) {
      const int win_end = min(win + kWin, kv_end);
      const int win_len = win_end - win;
      int n_active = 0;
      for (int off = 0; off < win_len; off += kThreads) {
        const int c = off + tid;
        bool active = false;
        half mh = __float2half(-INFINITY);
        if (c < win_len) {
          mh = mask_row[win + c];
          const float mf = __half2float(mh);
          active = !(isinf(mf) && mf < 0.0f);
        }
        const unsigned ballot = __ballot_sync(0xffffffffu, active);
        if (lane == 0) smem.warp_cnt[warp_id] = __popc(ballot);
        __syncthreads();
        int warp_off = 0;
        int sweep_tot = 0;
#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
          const int cnt = smem.warp_cnt[w];
          if (w < warp_id) warp_off += cnt;
          sweep_tot += cnt;
        }
        if (active) {
          const int dst = n_active + warp_off + __popc(ballot & ((1u << lane) - 1u));
          smem.compact_cells[dst] = static_cast<std::uint16_t>(c);
          smem.compact_mask[dst] = mh;
        }
        n_active += sweep_tot;
        __syncthreads();
      }
      if (n_active == 0) continue;

      const auto issue_compact = [&](int stage_idx, int a0) {
        const int rem = min(kTileKv, n_active - a0);
        if (tid < kTileKv) {
          s_mask[stage_idx][tid] =
              (tid < rem) ? (__half2float(smem.compact_mask[a0 + tid]) * kLog2E) : -INFINITY;
        }
        if constexpr (kFp8 && kDk == 512 && kDv == 512 && kGroups == 4) {
          const int j = warp_id;
          const bool cell_valid = j < rem;
          const char* cell_ptr =
              cell_valid
                  ? (k_ptr + static_cast<std::size_t>(win + smem.compact_cells[a0 + j]) * k_nb1)
                  : k_ptr;
          CpAsync16Pred(&s_kv[stage_idx][j][lane * 16], cell_ptr + lane * 16, cell_valid ? 16 : 0);
          if (lane == 0) {
            CpAsync16Pred(&s_kv[stage_idx][j][kScaleByteOff], cell_ptr + kScaleByteOff,
                          cell_valid ? 16 : 0);
          }
        } else {
#pragma unroll
          for (int chunk = tid; chunk < kTileChunks; chunk += kThreads) {
            const int j = chunk / kChunksPerCell;
            const int c = chunk % kChunksPerCell;
            const bool cell_valid = j < rem;
            const char* src =
                cell_valid
                    ? (k_ptr + static_cast<std::size_t>(win + smem.compact_cells[a0 + j]) * k_nb1 +
                       static_cast<std::size_t>(c) * 16U)
                    : k_ptr;
            CpAsync16Pred(&s_kv[stage_idx][j][c * kElemsPerChunk], src, cell_valid ? 16 : 0);
          }
        }
        CpAsyncCommit();
      };

      int stage = 0;
      issue_compact(stage, 0);
      for (int a0 = 0; a0 < n_active; a0 += kTileKv) {
        const int next_a0 = a0 + kTileKv;
        if (next_a0 < n_active) {
          issue_compact(stage ^ 1, next_a0);
          CpAsyncWait<1>();
        } else {
          CpAsyncWait<0>();
        }
        __syncthreads();
        compute_tile(stage);
        if (next_a0 < n_active) {
          __syncthreads();
          stage ^= 1;
        }
      }
    }
  } else {
    const auto tile_valid_bits = [&](int tile_kv) -> unsigned {
      const int rem = kv_end - tile_kv;
      bool active = false;
      if (lane < kTileKv && lane < rem) {
        const float m = __half2float(mask_row[tile_kv + lane]);
        active = !(isinf(m) && m < 0.0f);
      }
      return __ballot_sync(0xffffffffu, active);
    };

    const auto next_valid_tile = [&](int start_kv, unsigned& valid_bits_out) -> int {
      for (int t = start_kv; t < kv_end; t += kTileKv) {
        const unsigned vb = tile_valid_bits(t);
        if (vb != 0u) {
          valid_bits_out = vb;
          return t;
        }
      }
      valid_bits_out = 0u;
      return kv_end;
    };

    const auto issue_tile = [&](int stage, int tile_kv, unsigned valid_bits) {
      if (tid < kTileKv) {
        const int rem = kv_end - tile_kv;
        s_mask[stage][tid] =
            (tid < rem) ? (__half2float(mask_row[tile_kv + tid]) * kLog2E) : -INFINITY;
      }
      if constexpr (kFp8 && kDk == 512 && kDv == 512 && kGroups == 4) {
        const int j = warp_id;
        const bool cell_valid = ((valid_bits >> j) & 1u) != 0u;
        const int src_bytes = cell_valid ? 16 : 0;
        const char* cell_ptr =
            cell_valid ? (k_ptr + static_cast<std::size_t>(tile_kv + j) * k_nb1) : k_ptr;
        CpAsync16Pred(&s_kv[stage][j][lane * 16], cell_ptr + lane * 16, src_bytes);
        if (lane == 0) {
          CpAsync16Pred(&s_kv[stage][j][kScaleByteOff], cell_ptr + kScaleByteOff, src_bytes);
        }
      } else {
#pragma unroll
        for (int chunk = tid; chunk < kTileChunks; chunk += kThreads) {
          const int j = chunk / kChunksPerCell;
          const int c = chunk % kChunksPerCell;
          const bool cell_valid = ((valid_bits >> j) & 1u) != 0u;
          const int src_bytes = cell_valid ? 16 : 0;
          const char* src = cell_valid ? (k_ptr + static_cast<std::size_t>(tile_kv + j) * k_nb1 +
                                          static_cast<std::size_t>(c) * 16U)
                                       : k_ptr;
          CpAsync16Pred(&s_kv[stage][j][c * kElemsPerChunk], src, src_bytes);
        }
      }
      CpAsyncCommit();
    };

    unsigned cur_valid = 0u;
    int cur_kv = next_valid_tile(kv_start, cur_valid);
    if (cur_kv < kv_end) {
      int stage = 0;
      issue_tile(stage, cur_kv, cur_valid);

      while (cur_kv < kv_end) {
        unsigned next_valid = 0u;
        const int next_kv = next_valid_tile(cur_kv + kTileKv, next_valid);
        if (next_kv < kv_end) {
          issue_tile(stage ^ 1, next_kv, next_valid);
          CpAsyncWait<1>();
        } else {
          CpAsyncWait<0>();
        }
        __syncthreads();
        compute_tile(stage);
        if (next_kv < kv_end) {
          __syncthreads();
          stage ^= 1;
        }
        cur_kv = next_kv;
      }
    }
  }

  // Write final output directly when splits == 1, else write normalized F32 partial O + (m, l).
  const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
  const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;

  if (splits == 1) {
    if (h0 < args.n_heads) {
      const std::size_t off0 =
          (static_cast<std::size_t>(row) * static_cast<std::size_t>(args.n_heads) +
           static_cast<std::size_t>(h0)) *
          static_cast<std::size_t>(kDv);
#pragma unroll
      for (int dt = 0; dt < kDvTiles; ++dt) {
        const int d = dv_warp_base + dt * 8 + 2 * tig;
        if constexpr (kOutF16) {
          *reinterpret_cast<half2*>(static_cast<half*>(args.dst) + off0 + d) =
              __floats2half2_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        } else {
          *reinterpret_cast<float2*>(static_cast<float*>(args.dst) + off0 + d) =
              make_float2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
      }
    }
    if (h1 < args.n_heads) {
      const std::size_t off1 =
          (static_cast<std::size_t>(row) * static_cast<std::size_t>(args.n_heads) +
           static_cast<std::size_t>(h1)) *
          static_cast<std::size_t>(kDv);
#pragma unroll
      for (int dt = 0; dt < kDvTiles; ++dt) {
        const int d = dv_warp_base + dt * 8 + 2 * tig;
        if constexpr (kOutF16) {
          *reinterpret_cast<half2*>(static_cast<half*>(args.dst) + off1 + d) =
              __floats2half2_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        } else {
          *reinterpret_cast<float2*>(static_cast<float*>(args.dst) + off1 + d) =
              make_float2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
      }
    }
  } else {
    if (h0 < args.n_heads) {
      const std::size_t slot0 = partial_row_base_slot +
                                static_cast<std::size_t>(h0) * static_cast<std::size_t>(splits) +
                                static_cast<std::size_t>(split_id);
      float* po0 = args.partial_o + slot0 * static_cast<std::size_t>(kDv);
#pragma unroll
      for (int dt = 0; dt < kDvTiles; ++dt) {
        const int d = dv_warp_base + dt * 8 + 2 * tig;
        *reinterpret_cast<float2*>(po0 + d) =
            make_float2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
      }
      if (w_in_grp == 0 && tig == 0) {
        args.partial_ml[slot0] = make_float2(m0, l0);
      }
    }
    if (h1 < args.n_heads) {
      const std::size_t slot1 = partial_row_base_slot +
                                static_cast<std::size_t>(h1) * static_cast<std::size_t>(splits) +
                                static_cast<std::size_t>(split_id);
      float* po1 = args.partial_o + slot1 * static_cast<std::size_t>(kDv);
#pragma unroll
      for (int dt = 0; dt < kDvTiles; ++dt) {
        const int d = dv_warp_base + dt * 8 + 2 * tig;
        *reinterpret_cast<float2*>(po1 + d) =
            make_float2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
      }
      if (w_in_grp == 0 && tig == 0) {
        args.partial_ml[slot1] = make_float2(m1, l1);
      }
    }
  }

  ggml_cuda_pdl_lc();
}

template <int kDv, typename ArgsT = MlaCombineArgs, bool kOutF16 = false>
__global__ void __launch_bounds__(256) MlaDecodeCombineKernel(const __grid_constant__ ArgsT args) {
  ggml_cuda_pdl_sync();
#if defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
  asm volatile("" : : : "memory");
#endif

  const int head = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  int splits = 0;
  std::size_t base_slot = 0;
  if constexpr (std::is_same_v<ArgsT, MlaOwnerCombineArgs>) {
    const int owner = row / args.rows_per_owner;
    const int local_row = row - owner * args.rows_per_owner;
    splits = args.splits[owner];
    if (splits <= 1) {
      ggml_cuda_pdl_lc();
      return;
    }
    base_slot = static_cast<std::size_t>(args.partial_slot_offset[owner]) +
                (static_cast<std::size_t>(local_row) * static_cast<std::size_t>(args.n_heads) +
                 static_cast<std::size_t>(head)) *
                    static_cast<std::size_t>(splits);
  } else {
    splits = args.splits;
    base_slot = (static_cast<std::size_t>(row) * static_cast<std::size_t>(args.n_heads) +
                 static_cast<std::size_t>(head)) *
                static_cast<std::size_t>(splits);
  }

  __shared__ float s_weights[kMaxSplits];

  if (tid == 0) {
    float m_max = -INFINITY;
    for (int s = 0; s < splits; ++s) {
      const float2 ml = args.partial_ml[base_slot + s];
      if (ml.y > 0.0f) m_max = fmaxf(m_max, ml.x);
    }
    float l_sum = 0.0f;
    for (int s = 0; s < splits; ++s) {
      const float2 ml = args.partial_ml[base_slot + s];
      if (ml.y > 0.0f) {
        const float w = ml.y * exp2f(ml.x - m_max);
        s_weights[s] = w;
        l_sum += w;
      } else {
        s_weights[s] = 0.0f;
      }
    }
    const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    for (int s = 0; s < splits; ++s) {
      s_weights[s] *= inv_l;
    }
  }
  __syncthreads();

  const std::size_t out_off =
      (static_cast<std::size_t>(row) * static_cast<std::size_t>(args.n_heads) +
       static_cast<std::size_t>(head)) *
      static_cast<std::size_t>(kDv);

  constexpr int kDvF2Total = kDv / 2;
  if constexpr (kDvF2Total <= 256) {
    float2 acc = make_float2(0.0f, 0.0f);
    if (tid < kDvF2Total) {
      for (int s = 0; s < splits; ++s) {
        const float w = s_weights[s];
        if (w > 0.0f) {
          const auto* po_f2 = reinterpret_cast<const float2*>(
              args.partial_o + (base_slot + s) * static_cast<std::size_t>(kDv));
          const float2 v = po_f2[tid];
          acc.x = fmaf(w, v.x, acc.x);
          acc.y = fmaf(w, v.y, acc.y);
        }
      }
    }
    ggml_cuda_pdl_lc();
    if (tid < kDvF2Total) {
      if constexpr (kOutF16) {
        reinterpret_cast<half2*>(static_cast<half*>(args.dst) + out_off)[tid] =
            __floats2half2_rn(acc.x, acc.y);
      } else {
        reinterpret_cast<float2*>(static_cast<float*>(args.dst) + out_off)[tid] = acc;
      }
    }
  } else {
    for (int d = tid; d < kDvF2Total; d += 256) {
      float2 acc = make_float2(0.0f, 0.0f);
      for (int s = 0; s < splits; ++s) {
        const float w = s_weights[s];
        if (w > 0.0f) {
          const auto* po_f2 = reinterpret_cast<const float2*>(
              args.partial_o + (base_slot + s) * static_cast<std::size_t>(kDv));
          const float2 v = po_f2[d];
          acc.x = fmaf(w, v.x, acc.x);
          acc.y = fmaf(w, v.y, acc.y);
        }
      }
      if constexpr (kOutF16) {
        reinterpret_cast<half2*>(static_cast<half*>(args.dst) + out_off)[d] =
            __floats2half2_rn(acc.x, acc.y);
      } else {
        reinterpret_cast<float2*>(static_cast<float*>(args.dst) + out_off)[d] = acc;
      }
    }
    ggml_cuda_pdl_lc();
  }
}

// Dequantizes a [512, n_kv] split-precision FP8 E4M3 NoPE latent KV cache
// slice (512 FP8 values + 4x F32 block-128 scales per cell) once into F16
// [512, n_kv] scratch for multi-row FA2 Tensor-Core prefill.
__global__ void __launch_bounds__(128)
    DequantMlaNope512Fp8ToF16Kernel(const char* __restrict__ src, std::size_t src_nb1,
                                    half* __restrict__ dst, int n_kv) {
  ggml_cuda_pdl_sync();
  const int cell = (static_cast<int>(blockIdx.x) * 4) + static_cast<int>(threadIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (cell < n_kv) {
    const char* cell_ptr = src + (static_cast<std::size_t>(cell) * src_nb1);
    const uint4 raw_vec = *reinterpret_cast<const uint4*>(cell_ptr + (lane * 16));
    const float sc_lane = (lane < 4) ? reinterpret_cast<const float*>(cell_ptr + 512)[lane] : 0.0f;
    const float sc = __shfl_sync(0xffffffffU, sc_lane, lane >> 3);

    const auto* words = reinterpret_cast<const std::uint32_t*>(&raw_vec);
    std::uint32_t out_h2[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint16_t lo = static_cast<std::uint16_t>(words[i] & 0xffffU);
      const std::uint16_t hi = static_cast<std::uint16_t>(words[i] >> 16U);
      const __half2_raw cvt_lo = __nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3);
      const __half2_raw cvt_hi = __nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3);
      const float2 f_lo = __half22float2(*reinterpret_cast<const __half2*>(&cvt_lo));
      const float2 f_hi = __half22float2(*reinterpret_cast<const __half2*>(&cvt_hi));
      out_h2[i * 2 + 0] = PackHalf2(__floats2half2_rn(f_lo.x * sc, f_lo.y * sc));
      out_h2[i * 2 + 1] = PackHalf2(__floats2half2_rn(f_hi.x * sc, f_hi.y * sc));
    }
    uint4 out0;
    uint4 out1;
    std::memcpy(&out0, &out_h2[0], sizeof(out0));
    std::memcpy(&out1, &out_h2[4], sizeof(out1));
    auto* dst_u4 = reinterpret_cast<uint4*>(dst + (static_cast<std::size_t>(cell) * 512ULL));
    dst_u4[lane * 2 + 0] = out0;
    dst_u4[lane * 2 + 1] = out1;
  } else {
    const uint4 zero = make_uint4(0U, 0U, 0U, 0U);
    auto* dst_u4 = reinterpret_cast<uint4*>(dst + (static_cast<std::size_t>(cell) * 512ULL));
    dst_u4[lane * 2 + 0] = zero;
    dst_u4[lane * 2 + 1] = zero;
  }
  ggml_cuda_pdl_lc();
}

// Copies and aligns an unaligned F16 mask [n_kv, n_rows] to 8-half (16B) stride
// for FA2 ClassifyTiles uint4 inspection, padding tail columns with -inf.
__global__ void __launch_bounds__(256)
    PadMaskF16Kernel(const char* __restrict__ src, std::size_t src_nb1, half* __restrict__ dst,
                     int n_rows, int n_kv, int n_kv_pad8) {
  ggml_cuda_pdl_sync();
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  constexpr std::uint16_t kNegInfHalfBits = 0xfc00U;
  if (row < n_rows) {
    const auto* in_row =
        reinterpret_cast<const half*>(src + (static_cast<std::size_t>(row) * src_nb1));
    half* out_row = dst + (static_cast<std::size_t>(row) * static_cast<std::size_t>(n_kv_pad8));
    half neg_inf;
    std::memcpy(&neg_inf, &kNegInfHalfBits, sizeof(neg_inf));
    for (int c = tid; c < n_kv_pad8; c += 256) {
      out_row[c] = (c < n_kv) ? in_row[c] : neg_inf;
    }
  }
  ggml_cuda_pdl_lc();
}

bool SupportsF16MmaDevice(int device_cc) {
  if (!GGML_CUDA_CC_IS_NVIDIA(device_cc)) return false;
  const auto arch = static_cast<std::uint32_t>(device_cc / 10);
  return (execution::FeaturesForArch(arch) & execution::kF16Mma) != 0U;
}

struct Fa2Nope512Plan {
  bool eligible = false;
  int cc = 0;
  int cells = 0;
  bool pad_mask = false;
  std::uint64_t kv_bytes = 0;
  std::uint64_t mask_pad_bytes = 0;
  std::uint64_t tile_class_bytes = 0;
  std::uint64_t scratch_total = 0;
  fa2::Tile tile{};
};

Fa2Nope512Plan ChooseFa2Nope512Plan(int device_cc, int nsm, const ggml_tensor* node, bool fp8_kv) {
  Fa2Nope512Plan plan{};
  if (!FlashAttnCausalMask(node) || node->op_params[kFlashAttnSparseParam] != 0) return plan;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  const int head_k = static_cast<int>(q->ne[0]);
  const int head_v = static_cast<int>(v->ne[0]);
  const int n_rows = static_cast<int>(q->ne[1]);
  const int n_heads = static_cast<int>(q->ne[2]);
  const int n_kv = static_cast<int>(k->ne[1]);
  constexpr int kFa2Nope512MinRows = 64;
  if (head_k != 512 || head_v != 512 || n_rows < kFa2Nope512MinRows || n_kv <= 0) {
    return plan;
  }
  if (q->ne[3] != 1 || k->ne[2] != 1 || k->ne[3] != 1 || v->ne[2] != 1 || v->ne[3] != 1 ||
      mask->ne[2] != 1 || mask->ne[3] != 1) {
    return plan;
  }
  if (mask->type != GGML_TYPE_F16 || (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_F16) ||
      (q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_F16) ||
      q->nb[0] != ggml_type_size(q->type)) {
    return plan;
  }
  if (!detail::Aligned(q, 16) || (q->nb[1] % 16U) != 0U || (q->nb[2] % 16U) != 0U ||
      !detail::Aligned(node, 16) || (node->nb[1] % 16U) != 0U || (node->nb[2] % 16U) != 0U) {
    return plan;
  }
  if (fp8_kv) {
    // CheckFlashAttnMlaFp8 stores E4M3 split-precision KV cells in GGML_TYPE_I8.
    if (k->type != GGML_TYPE_I8 || v->data != k->data || v->nb[1] != k->nb[1] ||
        !detail::Aligned(k, 16) || (k->nb[1] % 16U) != 0U) {
      return plan;
    }
  } else {
    if (k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || !detail::Aligned(k, 16) ||
        (k->nb[1] % 16U) != 0U || !detail::Aligned(v, 16) || (v->nb[1] % 16U) != 0U) {
      return plan;
    }
  }
  if (!SupportsF16MmaDevice(device_cc)) return plan;
  const int cc = device_cc / 10;
  const fa2::Tile tile = fa2::TileFor(512, cc, nsm, n_rows, n_heads, /*masked=*/true);
  if (tile.block_m == 0 || tile.block_n <= 0) return plan;
  if (!fp8_kv && (n_kv % tile.block_n) != 0) return plan;

  const std::int64_t cells_aligned_64 =
      ((static_cast<std::int64_t>(n_kv) + tile.block_n - 1) / tile.block_n) * tile.block_n;
  if (cells_aligned_64 > std::numeric_limits<int>::max()) return plan;
  const int cells_aligned = static_cast<int>(cells_aligned_64);
  plan.eligible = true;
  plan.cc = cc;
  plan.cells = cells_aligned;
  plan.tile = tile;
  if (fp8_kv) {
    plan.kv_bytes = RoundUp(static_cast<std::uint64_t>(cells_aligned) * 512ULL * sizeof(half));
  }
  plan.pad_mask = (cells_aligned != n_kv) || !detail::Aligned(mask, 16) ||
                  (mask->nb[1] % 16U) != 0U ||
                  mask->ne[0] < static_cast<std::int64_t>(cells_aligned);
  if (plan.pad_mask) {
    plan.mask_pad_bytes = RoundUp(static_cast<std::uint64_t>(n_rows) *
                                  static_cast<std::uint64_t>(cells_aligned) * sizeof(half));
  }
  plan.tile_class_bytes = RoundUp(
      static_cast<std::uint64_t>(fa2::TileClassBytes(tile, n_rows, cells_aligned, /*images=*/1)));
  plan.scratch_total = plan.kv_bytes + plan.mask_pad_bytes + plan.tile_class_bytes;
  return plan;
}

}  // namespace

MlaSplitConfig ChooseMlaSplitConfig(int nsm, std::size_t l2_bytes, int head_k, int head_v,
                                    int n_heads, int n_rows, int n_kv, bool row_invariant) {
  MlaSplitConfig cfg{};
  cfg.groups = n_heads <= 16 ? 1 : (n_heads >= 48 ? 4 : 2);
  (void)head_k;
  const int heads_per_cta = cfg.groups * 16;
  cfg.head_groups = (n_heads + heads_per_cta - 1) / heads_per_cta;
  const int effective_rows = row_invariant ? 1 : std::max(1, n_rows);
  const int base_ctas = effective_rows * cfg.head_groups;
  const int target_ctas = nsm;
  const std::int64_t n_kv_64 = n_kv;
  std::int64_t max_splits = std::clamp<std::int64_t>(
      (n_kv_64 + kMinCellsPerSplit - 1) / kMinCellsPerSplit, 1, kMaxSplits);
  // Keep split-K partial_o scratch within half of queried L2 so combine reads hit L2.
  if (l2_bytes > 0U) {
    const std::uint64_t l2_cap = static_cast<std::uint64_t>(l2_bytes) / 2ULL;
    const std::uint64_t per_split_bytes = static_cast<std::uint64_t>(effective_rows) *
                                          static_cast<std::uint64_t>(std::max(1, n_heads)) *
                                          static_cast<std::uint64_t>(std::max(1, head_v)) *
                                          sizeof(float);
    const std::int64_t l2_max_splits = static_cast<std::int64_t>(
        std::max<std::uint64_t>(1ULL, l2_cap / std::max<std::uint64_t>(1ULL, per_split_bytes)));
    max_splits = std::min(max_splits, l2_max_splits);
  }
  int splits =
      std::clamp((target_ctas + base_ctas - 1) / base_ctas, 1, static_cast<int>(max_splits));
  int cells_per_split = n_kv;
  if (splits > 1) {
    const std::int64_t per = ((n_kv_64 + splits - 1) / splits + kTileKv - 1) / kTileKv * kTileKv;
    cells_per_split = static_cast<int>(std::max<std::int64_t>(per, kTileKv));
    splits = static_cast<int>((n_kv_64 + cells_per_split - 1) / cells_per_split);
  }
  cfg.splits = splits;
  cfg.cells_per_split = cells_per_split;
  if (splits > 1) {
    const std::uint64_t slots = static_cast<std::uint64_t>(n_rows) *
                                static_cast<std::uint64_t>(n_heads) *
                                static_cast<std::uint64_t>(splits);
    cfg.scratch_o_bytes = RoundUp(slots * static_cast<std::uint64_t>(head_v) * sizeof(float));
    cfg.scratch_total = cfg.scratch_o_bytes + RoundUp(slots * sizeof(float2));
  }
  return cfg;
}

namespace {

template <bool kFp8>
std::expected<void, KernelFailure> LaunchFlashAttnMlaDecode(LaunchContext& launch,
                                                            ggml_tensor* node,
                                                            const MlaSplitConfig& cfg);

template <bool kFp8>
std::expected<void, KernelFailure> LaunchFa2Nope512Prefill(LaunchContext& launch, ggml_tensor* node,
                                                           int nsm,
                                                           const Fa2Nope512Plan& fa2_plan) {
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  const int n_heads = static_cast<int>(q->ne[2]);
  const int n_rows = static_cast<int>(q->ne[1]);
  const int n_kv = static_cast<int>(k->ne[1]);
  float scale = 1.0f;
  std::memcpy(&scale, node->op_params, sizeof(scale));

  bool prepared_ok = true;
  bool launched_ok = true;
  auto status =
      launch.Run(base::Bytes(fa2_plan.scratch_total), [&](ggml_backend_cuda_context& context) {
        static PerDeviceOnce prepared;
        prepared_ok =
            prepared.Ensure(launch.device(), [&] { return fa2::Prepare(512, fa2_plan.cc); });
        if (!prepared_ok) return;

        std::size_t alloc_size = 0;
        void* scratch = context.pool().alloc(fa2_plan.scratch_total, &alloc_size);

        auto* base_ptr = static_cast<char*>(scratch);
        std::size_t off = 0;

        half* kv_f16 = nullptr;
        if constexpr (kFp8) {
          kv_f16 = reinterpret_cast<half*>(base_ptr + off);
          off += fa2_plan.kv_bytes;
          const int blocks = fa2_plan.cells / 4;
          const ggml_cuda_kernel_launch_params dp(dim3(static_cast<unsigned>(blocks)), dim3(32, 4),
                                                  0, context.stream());
          ggml_cuda_kernel_launch(DequantMlaNope512Fp8ToF16Kernel, dp,
                                  static_cast<const char*>(k->data), k->nb[1], kv_f16, n_kv);
        }

        const half* mask_ptr = static_cast<const half*>(mask->data);
        int mask_row_halves = static_cast<int>(mask->nb[1] / sizeof(half));
        if (fa2_plan.pad_mask) {
          auto* mask_pad = reinterpret_cast<half*>(base_ptr + off);
          off += fa2_plan.mask_pad_bytes;
          const ggml_cuda_kernel_launch_params mp(dim3(static_cast<unsigned>(n_rows)), dim3(256), 0,
                                                  context.stream());
          ggml_cuda_kernel_launch(PadMaskF16Kernel, mp, static_cast<const char*>(mask->data),
                                  mask->nb[1], mask_pad, n_rows, n_kv, fa2_plan.cells);
          mask_ptr = mask_pad;
          mask_row_halves = fa2_plan.cells;
        }

        auto* classes_ptr = reinterpret_cast<std::uint32_t*>(base_ptr + off);
        fa2::Args fa_args{};
        fa_args.q = q->data;
        fa_args.q_is_f16 = (q->type == GGML_TYPE_F16);
        fa_args.q_row = static_cast<std::int64_t>(q->nb[1] / ggml_type_size(q->type));
        fa_args.q_head = static_cast<std::int64_t>(q->nb[2] / ggml_type_size(q->type));
        fa_args.q_image = static_cast<std::int64_t>(q->nb[3] / ggml_type_size(q->type));
        if constexpr (kFp8) {
          fa_args.k = kv_f16;
          fa_args.v = kv_f16;
          fa_args.k_row = 512;
          fa_args.v_row = 512;
        } else {
          fa_args.k = k->data;
          fa_args.v = v->data;
          fa_args.k_row = static_cast<std::int64_t>(k->nb[1] / sizeof(half));
          fa_args.v_row = static_cast<std::int64_t>(v->nb[1] / sizeof(half));
        }
        fa_args.k_head = 0;
        fa_args.v_head = 0;
        fa_args.k_image = 0;
        fa_args.v_image = 0;
        fa_args.mask = mask_ptr;
        fa_args.mask_row = mask_row_halves;
        fa_args.mask_image = 0;
        const bool out_f16 = (node->type == GGML_TYPE_F16);
        const std::size_t out_el = out_f16 ? sizeof(half) : sizeof(float);
        fa_args.o = node->data;
        fa_args.o_type = out_f16 ? fa2::OutputType::kF16 : fa2::OutputType::kF32;
        fa_args.o_head = static_cast<std::int64_t>(node->nb[1] / out_el);
        fa_args.o_row = static_cast<std::int64_t>(node->nb[2] / out_el);
        fa_args.o_image = static_cast<std::int64_t>(node->nb[3] / out_el);
        fa_args.classes = classes_ptr;
        fa_args.classes_ready = false;
        fa_args.images = 1;
        fa_args.rows = n_rows;
        fa_args.cells = fa2_plan.cells;
        fa_args.heads = n_heads;
        fa_args.kv_heads = 1;
        fa_args.scale = scale;
        fa_args.softcap = 0.0f;
        launched_ok = fa2::Launch(fa_args, 512, fa2_plan.cc, nsm, context.stream());
        context.pool().free(scratch, alloc_size);
      });
  if (!status) return status;
  if (!prepared_ok) {
    return detail::Rejected("FA2 prefill shared memory limit");
  }
  if (!launched_ok) {
    return detail::Rejected("FA2 D=512 multi-row prefill rejected by launcher");
  }
  return {};
}

template <bool kFp8>
std::expected<void, KernelFailure> LaunchFlashAttnMlaDecode(LaunchContext& launch,
                                                            ggml_tensor* node,
                                                            const MlaSplitConfig& cfg) {
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  const int head_k = static_cast<int>(q->ne[0]);
  const int head_v = static_cast<int>(v->ne[0]);
  const int n_heads = static_cast<int>(q->ne[2]);
  const int n_rows = static_cast<int>(q->ne[1]);
  const int n_kv = static_cast<int>(k->ne[1]);
  float scale = 1.0f;
  std::memcpy(&scale, node->op_params, sizeof(scale));

  return launch.Run(base::Bytes(cfg.scratch_total), [&](ggml_backend_cuda_context& context) {
    std::size_t alloc_size = 0;
    void* scratch =
        cfg.scratch_total > 0 ? context.pool().alloc(cfg.scratch_total, &alloc_size) : nullptr;
    float* partial_o = static_cast<float*>(scratch);
    float2* partial_ml =
        scratch != nullptr
            ? reinterpret_cast<float2*>(static_cast<char*>(scratch) + cfg.scratch_o_bytes)
            : nullptr;

    const bool out_f16 = (node->type == GGML_TYPE_F16);
    MlaSplitArgs args{};
    args.q = static_cast<const char*>(q->data);
    args.k = static_cast<const char*>(k->data);
    args.mask = static_cast<const char*>(mask->data);
    args.dst = node->data;
    args.partial_o = partial_o;
    args.partial_ml = partial_ml;
    args.q_nb1 = q->nb[1];
    args.q_nb2 = q->nb[2];
    args.k_nb1 = k->nb[1];
    args.mask_nb1 = mask->nb[1];
    args.n_heads = n_heads;
    args.n_rows = n_rows;
    args.n_kv = n_kv;
    args.splits = cfg.splits;
    args.cells_per_split = cfg.cells_per_split;
    args.scale = scale;

    const dim3 grid(static_cast<unsigned>(cfg.splits), static_cast<unsigned>(cfg.head_groups),
                    static_cast<unsigned>(n_rows));
    const dim3 block(static_cast<unsigned>(cfg.groups * 128));
    const auto launch_split =
        [&]<int kDk, int kDv, int kGroups, bool kCompact = false, bool kOutF16 = false>() {
          constexpr std::size_t kSmem = sizeof(MlaSplitSmem<kDk, kDv, kGroups, kFp8, kCompact>);
          if constexpr (kSmem > 48U * 1024U) {
            static PerDeviceOnce raised;
            (void)raised.Ensure(launch.device(), [] {
              if (cudaFuncSetAttribute(
                      MlaMmaSplitKernel<kDk, kDv, kGroups, kFp8, MlaSplitArgs, kCompact, kOutF16>,
                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                      static_cast<int>(kSmem)) == cudaSuccess) {
                return true;
              }
              (void)cudaGetLastError();
              return false;
            });
          }
          const ggml_cuda_kernel_launch_params lp(grid, block, kSmem, context.stream());
          ggml_cuda_kernel_launch(
              MlaMmaSplitKernel<kDk, kDv, kGroups, kFp8, MlaSplitArgs, kCompact, kOutF16>, lp,
              args);
        };

    const auto dispatch_split = [&]<bool kOutF16>() {
      if (head_k == 576) {
        const bool compact = (cfg.splits == 1 && n_rows >= 16 && n_kv >= 128);
        if (cfg.groups == 1) {
          if (compact) {
            launch_split.template operator()<576, 512, 1, true, kOutF16>();
          } else {
            launch_split.template operator()<576, 512, 1, false, kOutF16>();
          }
        } else if (cfg.groups == 2) {
          if (compact) {
            launch_split.template operator()<576, 512, 2, true, kOutF16>();
          } else {
            launch_split.template operator()<576, 512, 2, false, kOutF16>();
          }
        } else {
          if (compact) {
            launch_split.template operator()<576, 512, 4, true, kOutF16>();
          } else {
            launch_split.template operator()<576, 512, 4, false, kOutF16>();
          }
        }
      } else if (head_k == 512) {
        const bool compact = (cfg.splits == 1 && n_rows >= 16 && n_kv >= 128);
        if (cfg.groups == 1) {
          if (compact) {
            launch_split.template operator()<512, 512, 1, true, kOutF16>();
          } else {
            launch_split.template operator()<512, 512, 1, false, kOutF16>();
          }
        } else if (cfg.groups == 2) {
          if (compact) {
            launch_split.template operator()<512, 512, 2, true, kOutF16>();
          } else {
            launch_split.template operator()<512, 512, 2, false, kOutF16>();
          }
        } else {
          if (compact) {
            launch_split.template operator()<512, 512, 4, true, kOutF16>();
          } else {
            launch_split.template operator()<512, 512, 4, false, kOutF16>();
          }
        }
      } else {
        if (cfg.groups == 1) {
          launch_split.template operator()<320, 256, 1, false, kOutF16>();
        } else if (cfg.groups == 2) {
          launch_split.template operator()<320, 256, 2, false, kOutF16>();
        } else {
          launch_split.template operator()<320, 256, 4, false, kOutF16>();
        }
      }
    };

    if (out_f16) {
      dispatch_split.template operator()<true>();
    } else {
      dispatch_split.template operator()<false>();
    }

    if (cfg.splits > 1) {
      MlaCombineArgs cargs{};
      cargs.partial_o = partial_o;
      cargs.partial_ml = partial_ml;
      cargs.dst = node->data;
      cargs.n_heads = n_heads;
      cargs.n_rows = n_rows;
      cargs.splits = cfg.splits;
      const ggml_cuda_kernel_launch_params cp(
          dim3(static_cast<unsigned>(n_heads), static_cast<unsigned>(n_rows)), dim3(256), 0,
          context.stream());
      if (out_f16) {
        if (head_v == 512) {
          ggml_cuda_kernel_launch(MlaDecodeCombineKernel<512, MlaCombineArgs, true>, cp, cargs);
        } else {
          ggml_cuda_kernel_launch(MlaDecodeCombineKernel<256, MlaCombineArgs, true>, cp, cargs);
        }
      } else {
        if (head_v == 512) {
          ggml_cuda_kernel_launch(MlaDecodeCombineKernel<512, MlaCombineArgs, false>, cp, cargs);
        } else {
          ggml_cuda_kernel_launch(MlaDecodeCombineKernel<256, MlaCombineArgs, false>, cp, cargs);
        }
      }
      context.pool().free(scratch, alloc_size);
    }
  });
}

}  // namespace

bool SupportsMlaSplitKvDecode(const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT) return false;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  if (q == nullptr || k == nullptr || v == nullptr || mask == nullptr || node->src[4] != nullptr) {
    return false;
  }
  const bool shape_576 = q->ne[0] == 576 && k->ne[0] == 576 && v->ne[0] == 512;
  const bool shape_512 = q->ne[0] == 512 && k->ne[0] == 512 && v->ne[0] == 512;
  const bool shape_320 = q->ne[0] == 320 && k->ne[0] == 320 && v->ne[0] == 256;
  if (!shape_576 && !shape_512 && !shape_320) return false;
  const std::int64_t max_rows = (shape_512 || shape_576) ? 65535 : 64;
  if (q->ne[1] < 1 || q->ne[1] > max_rows || q->ne[2] < 1 || q->ne[2] > 65535 || k->ne[2] != 1 ||
      q->ne[3] != 1 || k->ne[3] != 1) {
    return false;
  }
  if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
      mask->type != GGML_TYPE_F16 || (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_F16)) {
    return false;
  }
  if (v->data != k->data || v->nb[0] != k->nb[0] || v->nb[1] != k->nb[1]) {
    return false;
  }
  if (mask->nb[0] != sizeof(ggml_fp16_t) || mask->nb[1] % sizeof(ggml_fp16_t) != 0 ||
      reinterpret_cast<std::uintptr_t>(mask->data) % sizeof(ggml_fp16_t) != 0) {
    return false;
  }
  return true;
}

std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMlaDecode(const LaunchContext& launch,
                                                                      const ggml_tensor* node) {
  if (auto checked = CheckFlashAttnMmaMla(node); !checked) {
    return std::unexpected(checked.error());
  }
  if (!SupportsMlaSplitKvDecode(node)) {
    return detail::Rejected("node is not eligible for warp-grouped split-KV MLA decode");
  }
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const Fa2Nope512Plan fa2_plan =
      ChooseFa2Nope512Plan(device.cc, device.nsm, node, /*fp8_kv=*/false);
  if (fa2_plan.eligible) {
    const int n_rows = static_cast<int>(node->src[0]->ne[1]);
    const int n_heads = static_cast<int>(node->src[0]->ne[2]);
    const int row_blocks = (n_rows + fa2_plan.tile.block_m - 1) / fa2_plan.tile.block_m;
    FlashAttnMmaPlan plan{};
    plan.head = 512;
    plan.group = fa2_plan.tile.block_m;
    plan.columns = n_rows;
    plan.blocks = row_blocks * n_heads;
    plan.scratch = fa2_plan.scratch_total;
    return plan;
  }
  if (!SupportsF16MmaDevice(device.cc)) {
    return detail::Rejected(
        "split-KV MLA decode requires F16 Tensor-Core capability (execution::kF16Mma)");
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const MlaSplitConfig cfg = ChooseMlaSplitConfig(
      device.nsm, QueryL2CacheBytes(launch.device()), static_cast<int>(q->ne[0]),
      static_cast<int>(v->ne[0]), static_cast<int>(q->ne[2]), static_cast<int>(q->ne[1]),
      static_cast<int>(k->ne[1]));
  FlashAttnMmaPlan plan{};
  plan.head = static_cast<int>(q->ne[0]);
  plan.group = cfg.groups * 16;
  plan.columns = static_cast<int>(q->ne[1]);
  plan.blocks = cfg.splits * cfg.head_groups * static_cast<int>(q->ne[1]);
  plan.scratch = cfg.scratch_total;
  return plan;
}

std::expected<void, KernelFailure> FlashAttnMlaDecode(LaunchContext& launch, ggml_tensor* node) {
  auto plan = PlanFlashAttnMlaDecode(launch, node);
  if (!plan) return std::unexpected(plan.error());
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (const Fa2Nope512Plan fa2_plan =
          ChooseFa2Nope512Plan(device.cc, device.nsm, node, /*fp8_kv=*/false);
      fa2_plan.eligible) {
    return LaunchFa2Nope512Prefill<false>(launch, node, device.nsm, fa2_plan);
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const MlaSplitConfig cfg = ChooseMlaSplitConfig(
      device.nsm, QueryL2CacheBytes(launch.device()), static_cast<int>(q->ne[0]),
      static_cast<int>(v->ne[0]), static_cast<int>(q->ne[2]), static_cast<int>(q->ne[1]),
      static_cast<int>(k->ne[1]));
  return LaunchFlashAttnMlaDecode<false>(launch, node, cfg);
}

std::expected<FlashAttnPlan, KernelFailure> PlanFlashAttnMlaFp8(const LaunchContext& launch,
                                                                const ggml_tensor* node) {
  if (auto checked = CheckFlashAttnMlaFp8(node); !checked) {
    return std::unexpected(checked.error());
  }
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const Fa2Nope512Plan fa2_plan =
      ChooseFa2Nope512Plan(device.cc, device.nsm, node, /*fp8_kv=*/true);
  if (fa2_plan.eligible) {
    const int n_rows = static_cast<int>(node->src[0]->ne[1]);
    const int n_heads = static_cast<int>(node->src[0]->ne[2]);
    const int row_blocks = (n_rows + fa2_plan.tile.block_m - 1) / fa2_plan.tile.block_m;
    return FlashAttnPlan{.columns_per_block = fa2_plan.tile.block_m,
                         .parallel_blocks = row_blocks * n_heads,
                         .scratch = fa2_plan.scratch_total};
  }
  if (!SupportsF16MmaDevice(device.cc)) {
    return detail::Rejected(
        "FP8 split-KV MLA decode requires F16 Tensor-Core capability (execution::kF16Mma)");
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const MlaSplitConfig cfg = ChooseMlaSplitConfig(
      device.nsm, QueryL2CacheBytes(launch.device()), static_cast<int>(q->ne[0]),
      static_cast<int>(v->ne[0]), static_cast<int>(q->ne[2]), static_cast<int>(q->ne[1]),
      static_cast<int>(k->ne[1]));
  return FlashAttnPlan{.columns_per_block = static_cast<int>(q->ne[1]),
                       .parallel_blocks = cfg.splits * cfg.head_groups * static_cast<int>(q->ne[1]),
                       .scratch = cfg.scratch_total};
}

std::expected<void, KernelFailure> FlashAttnMlaFp8(LaunchContext& launch, ggml_tensor* node) {
  auto plan = PlanFlashAttnMlaFp8(launch, node);
  if (!plan) return std::unexpected(plan.error());
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (const Fa2Nope512Plan fa2_plan =
          ChooseFa2Nope512Plan(device.cc, device.nsm, node, /*fp8_kv=*/true);
      fa2_plan.eligible) {
    return LaunchFa2Nope512Prefill<true>(launch, node, device.nsm, fa2_plan);
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const MlaSplitConfig cfg = ChooseMlaSplitConfig(
      device.nsm, QueryL2CacheBytes(launch.device()), static_cast<int>(q->ne[0]),
      static_cast<int>(v->ne[0]), static_cast<int>(q->ne[2]), static_cast<int>(q->ne[1]),
      static_cast<int>(k->ne[1]));
  return LaunchFlashAttnMlaDecode<true>(launch, node, cfg);
}

namespace {

struct MlaOwnerSplitConfig {
  int groups = 2;
  int head_groups = 1;
  int max_splits = 1;
  int n_owners = 1;
  std::array<int, kMaxMlaOwners> splits{};
  std::array<int, kMaxMlaOwners> cells_per_split{};
  std::array<std::uint32_t, kMaxMlaOwners> partial_slot_offset{};
  std::uint64_t scratch_o_bytes = 0;
  std::uint64_t scratch_total = 0;
};

MlaOwnerSplitConfig ChooseMlaOwnerSplitConfig(int nsm, std::size_t l2_bytes,
                                              const FlashAttnOwners& in) {
  MlaOwnerSplitConfig cfg{};
  const int head_k = static_cast<int>(in.q->ne[0]);
  const int head_v = static_cast<int>(in.v[0]->ne[0]);
  const int n_heads = static_cast<int>(in.q->ne[2]);
  const int rows_per_owner = static_cast<int>(in.q->ne[1]);
  cfg.n_owners = static_cast<int>(in.owner_count);
  const int total_rows = rows_per_owner * cfg.n_owners;
  std::uint64_t total_slots = 0;
  for (std::size_t o = 0; o < static_cast<std::size_t>(cfg.n_owners); ++o) {
    const int n_kv = static_cast<int>(in.k[o]->ne[1]);
    const MlaSplitConfig ocfg =
        ChooseMlaSplitConfig(nsm, l2_bytes, head_k, head_v, n_heads, total_rows, n_kv);
    cfg.groups = ocfg.groups;
    cfg.head_groups = ocfg.head_groups;
    cfg.splits[o] = ocfg.splits;
    cfg.cells_per_split[o] = ocfg.cells_per_split;
    cfg.max_splits = std::max(cfg.max_splits, ocfg.splits);
    if (ocfg.splits > 1) {
      cfg.partial_slot_offset[o] = static_cast<std::uint32_t>(total_slots);
      total_slots += static_cast<std::uint64_t>(rows_per_owner) *
                     static_cast<std::uint64_t>(n_heads) * static_cast<std::uint64_t>(ocfg.splits);
    }
  }
  if (total_slots > 0) {
    cfg.scratch_o_bytes = RoundUp(total_slots * static_cast<std::uint64_t>(head_v) * sizeof(float));
    cfg.scratch_total = cfg.scratch_o_bytes + RoundUp(total_slots * sizeof(float2));
  }
  return cfg;
}

}  // namespace

std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnOwnersMla(const LaunchContext& launch,
                                                                      const ggml_tensor* node) {
  auto in = FlashAttnOwnersMlaFromNode(const_cast<ggml_tensor*>(node));
  if (!in) return std::unexpected(in.error());
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (!SupportsF16MmaDevice(device.cc)) {
    return detail::Rejected(
        "multi-owner split-KV MLA decode requires F16 Tensor-Core capability (execution::kF16Mma)");
  }
  const MlaOwnerSplitConfig cfg =
      ChooseMlaOwnerSplitConfig(device.nsm, QueryL2CacheBytes(launch.device()), *in);
  const int total_rows = static_cast<int>(in->q->ne[1]) * static_cast<int>(in->owner_count);
  FlashAttnMmaPlan plan{};
  plan.head = static_cast<int>(in->q->ne[0]);
  plan.group = cfg.groups * 16;
  plan.columns = total_rows;
  plan.blocks = cfg.max_splits * cfg.head_groups * total_rows;
  plan.scratch = cfg.scratch_total;
  return plan;
}

std::expected<void, KernelFailure> FlashAttnOwnersMla(LaunchContext& launch, ggml_tensor* node) {
  auto in = FlashAttnOwnersMlaFromNode(node);
  if (!in) return std::unexpected(in.error());
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (!SupportsF16MmaDevice(device.cc)) {
    return detail::Rejected(
        "multi-owner split-KV MLA decode requires F16 Tensor-Core capability (execution::kF16Mma)");
  }
  const MlaOwnerSplitConfig cfg =
      ChooseMlaOwnerSplitConfig(device.nsm, QueryL2CacheBytes(launch.device()), *in);
  const int head_k = static_cast<int>(in->q->ne[0]);
  const int head_v = static_cast<int>(in->v[0]->ne[0]);
  const int n_heads = static_cast<int>(in->q->ne[2]);
  const int rows_per_owner = static_cast<int>(in->q->ne[1]);
  const int n_owners = static_cast<int>(in->owner_count);
  const int total_rows = rows_per_owner * n_owners;

  return launch.Run(base::Bytes(cfg.scratch_total), [&](ggml_backend_cuda_context& context) {
    std::size_t alloc_size = 0;
    void* scratch =
        cfg.scratch_total > 0 ? context.pool().alloc(cfg.scratch_total, &alloc_size) : nullptr;
    float* partial_o = static_cast<float*>(scratch);
    float2* partial_ml =
        scratch != nullptr
            ? reinterpret_cast<float2*>(static_cast<char*>(scratch) + cfg.scratch_o_bytes)
            : nullptr;

    MlaOwnerSplitArgs args{};
    args.q = static_cast<const char*>(in->q->data);
    args.dst = static_cast<float*>(in->output->data);
    args.partial_o = partial_o;
    args.partial_ml = partial_ml;
    args.q_nb1 = in->q->nb[1];
    args.q_nb2 = in->q->nb[2];
    args.q_nb3 = in->q->nb[3];
    args.n_heads = n_heads;
    args.rows_per_owner = rows_per_owner;
    args.n_owners = n_owners;
    args.scale = in->scale;
    for (std::size_t o = 0; o < static_cast<std::size_t>(n_owners); ++o) {
      args.owners[o].k = static_cast<const char*>(in->k[o]->data);
      args.owners[o].mask = static_cast<const char*>(in->mask->data) + o * in->mask->nb[3];
      args.owners[o].k_nb1 = in->k[o]->nb[1];
      args.owners[o].mask_nb1 = in->mask->nb[1];
      args.owners[o].n_kv = static_cast<int>(in->k[o]->ne[1]);
      args.owners[o].splits = cfg.splits[o];
      args.owners[o].cells_per_split = cfg.cells_per_split[o];
      args.owners[o].partial_slot_offset = cfg.partial_slot_offset[o];
    }

    const bool fp8_kv = (in->k[0]->type == GGML_TYPE_I8);
    const dim3 grid(static_cast<unsigned>(cfg.max_splits), static_cast<unsigned>(cfg.head_groups),
                    static_cast<unsigned>(total_rows));
    const dim3 block(static_cast<unsigned>(cfg.groups * 128));
    const auto launch_split = [&]<int kDk, int kDv, int kGroups, bool kFp8>() {
      constexpr std::size_t kSmem = sizeof(MlaSplitSmem<kDk, kDv, kGroups, kFp8>);
      if constexpr (kSmem > 48U * 1024U) {
        static PerDeviceOnce raised;
        (void)raised.Ensure(launch.device(), [] {
          if (cudaFuncSetAttribute(MlaMmaSplitKernel<kDk, kDv, kGroups, kFp8, MlaOwnerSplitArgs>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(kSmem)) == cudaSuccess) {
            return true;
          }
          (void)cudaGetLastError();
          return false;
        });
      }
      const ggml_cuda_kernel_launch_params lp(grid, block, kSmem, context.stream());
      ggml_cuda_kernel_launch(MlaMmaSplitKernel<kDk, kDv, kGroups, kFp8, MlaOwnerSplitArgs>, lp,
                              args);
    };

    const auto dispatch_owner_groups = [&]<int kDk, int kDv, bool kFp8>() {
      if (cfg.groups == 1) {
        launch_split.template operator()<kDk, kDv, 1, kFp8>();
      } else if (cfg.groups == 2) {
        launch_split.template operator()<kDk, kDv, 2, kFp8>();
      } else {
        launch_split.template operator()<kDk, kDv, 4, kFp8>();
      }
    };

    if (head_k == 576) {
      if (fp8_kv) {
        dispatch_owner_groups.template operator()<576, 512, true>();
      } else {
        dispatch_owner_groups.template operator()<576, 512, false>();
      }
    } else if (head_k == 512) {
      if (fp8_kv) {
        dispatch_owner_groups.template operator()<512, 512, true>();
      } else {
        dispatch_owner_groups.template operator()<512, 512, false>();
      }
    } else {
      if (fp8_kv) {
        dispatch_owner_groups.template operator()<320, 256, true>();
      } else {
        dispatch_owner_groups.template operator()<320, 256, false>();
      }
    }

    if (cfg.max_splits > 1) {
      MlaOwnerCombineArgs cargs{};
      cargs.partial_o = partial_o;
      cargs.partial_ml = partial_ml;
      cargs.dst = static_cast<float*>(in->output->data);
      cargs.n_heads = n_heads;
      cargs.rows_per_owner = rows_per_owner;
      for (std::size_t o = 0; o < static_cast<std::size_t>(n_owners); ++o) {
        cargs.splits[o] = cfg.splits[o];
        cargs.partial_slot_offset[o] = cfg.partial_slot_offset[o];
      }
      const ggml_cuda_kernel_launch_params cp(
          dim3(static_cast<unsigned>(n_heads), static_cast<unsigned>(total_rows)), dim3(256), 0,
          context.stream());
      if (head_v == 512) {
        ggml_cuda_kernel_launch(MlaDecodeCombineKernel<512, MlaOwnerCombineArgs>, cp, cargs);
      } else {
        ggml_cuda_kernel_launch(MlaDecodeCombineKernel<256, MlaOwnerCombineArgs>, cp, cargs);
      }
      context.pool().free(scratch, alloc_size);
    }
  });
}

}  // namespace llmp::kernels::ggml
