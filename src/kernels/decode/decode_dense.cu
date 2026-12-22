// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Every template over the dense decoders: BF16 and F16.

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/templates.cuh"

namespace llmp::kernels::decode {
namespace {

__device__ __forceinline__ void Bf16CpAsync16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(src));
#else
  *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
}

__device__ __forceinline__ void Bf16CpAsyncCommit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n");
#endif
}

__device__ __forceinline__ void Bf16CpAsyncWait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group 0;\n");
#endif
}

// High-intensity bank-conflict-free grouped BF16 GEMM (BM in {64, 128}, BN=128,
// BK=32, kStride=40, 2 stages, 256 threads): reads raw BF16 weights directly
// into shared memory via 16-byte cp.async with zero BF16->F32->BF16 round-trip.
// BN=128 halves A reads and F32->BF16 conversions vs BN=64; kStride=40 BF16
// (80 B/row = 20 banks) makes ldmatrix.m8n8.x4 conflict-free with no XOR math.
template <int kBM>
__global__ void __launch_bounds__(256) Bf16GroupedPipeKernel(const Args a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static_assert(kBM == 64 || kBM == 128);
  constexpr int kBN = 128;
  constexpr int kBK = 32;
  constexpr int kStride = 40;  // 80 B/row: conflict-free ldmatrix.m8n8.x4
  constexpr int kWarpsM = 2;
  constexpr int kWarpsN = 8 / kWarpsM;  // 4
  constexpr int kWm = kBM / kWarpsM;    // 64 or 32
  constexpr int kWn = kBN / kWarpsN;    // 32
  constexpr int kMt = kWm / 16;         // 4 or 2
  constexpr int kNt = kWn / 8;          // 4
  constexpr int kATiles = kBM / 64;     // 2 or 1
  constexpr int kBTiles = kBN / 64;     // 2

  __shared__ __align__(16) __nv_bfloat16 as[2][kBM * kStride];
  __shared__ __align__(16) __nv_bfloat16 bs[2][kBN * kStride];

  const std::uint32_t e = blockIdx.y;
  const std::int32_t lo = __ldg(a.offsets + e);
  const std::int32_t hi = __ldg(a.offsets + e + 1);
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  if (begin >= end) return;

  const Operand w = a.experts[e];
  if (w.k != a.w.k || w.rows != a.w.rows) return;
  const std::uint32_t steps = w.k / kBK;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t wm = warp % kWarpsM;
  const std::uint32_t wn = warp / kWarpsM;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t n0 = blockIdx.x * static_cast<std::uint32_t>(kBN);
  const std::uint32_t tr = tid >> 2U;  // 0..63
  const std::uint32_t tc8 = tid & 3U;  // 0..3 (chunk of 8 BF16 = 16 B)
  const bool b_aligned16 = (((reinterpret_cast<std::uintptr_t>(w.data) | w.row_bytes) & 15U) == 0U);
  const std::uint8_t* b_base[kBTiles];
  bool b_live[kBTiles];
#pragma unroll
  for (int i = 0; i < kBTiles; ++i) {
    const std::uint32_t bn = n0 + tr + (static_cast<std::uint32_t>(i) * 64U);
    b_live[i] = bn < a.outputs;
    const std::uint32_t b_row = a.first + (b_live[i] ? bn : 0U);
    b_base[i] = w.data + (static_cast<std::uint64_t>(b_row) * w.row_bytes) + (tc8 * 16U);
  }

  const std::uint32_t a_ld = ((wm * kWm) + (lane & 15U)) * kStride + ((lane >> 4U) * 8U);
  const std::uint32_t b_ld =
      ((wn * kWn) + (lane & 7U) + ((lane >> 4U) * 8U)) * kStride + (((lane >> 3U) & 1U) * 8U);

  for (std::uint32_t m0 = begin; m0 < end; m0 += static_cast<std::uint32_t>(kBM)) {
    const float* xrow[kATiles];
    bool x_aligned16[kATiles];
#pragma unroll
    for (int i = 0; i < kATiles; ++i) {
      xrow[i] = nullptr;
      x_aligned16[i] = false;
      const std::uint32_t m = m0 + tr + (static_cast<std::uint32_t>(i) * 64U);
      if (m < end) {
        const std::int32_t pr = __ldg(a.pair_rows + m);
        if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
          const float* const ptr = a.x + (static_cast<std::uint64_t>(pr) * a.x_stride);
          xrow[i] = ptr;
          x_aligned16[i] = (reinterpret_cast<std::uintptr_t>(ptr) & 15U) == 0U;
        }
      }
    }

    auto issue_stage = [&](std::uint32_t st, int stage) {
      const std::uint32_t k0 = st * static_cast<std::uint32_t>(kBK);
#pragma unroll
      for (int i = 0; i < kBTiles; ++i) {
        const std::uint32_t r = tr + (static_cast<std::uint32_t>(i) * 64U);
        __nv_bfloat16* const b_dst = bs[stage] + (r * kStride) + (tc8 * 8U);
        if (b_live[i]) {
          const std::uint8_t* const b_src = b_base[i] + (k0 * 2U);
          if (b_aligned16) {
            Bf16CpAsync16(b_dst, b_src);
          } else {
            const auto* const s16 = reinterpret_cast<const std::uint16_t*>(b_src);
            auto* const d16 = reinterpret_cast<std::uint16_t*>(b_dst);
#pragma unroll
            for (int j = 0; j < 8; ++j) d16[j] = __ldg(s16 + j);
          }
        } else {
          *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
        }
      }
      Bf16CpAsyncCommit();
#pragma unroll
      for (int i = 0; i < kATiles; ++i) {
        const std::uint32_t r = tr + (static_cast<std::uint32_t>(i) * 64U);
        __nv_bfloat16* const a_dst = as[stage] + (r * kStride) + (tc8 * 8U);
        if (xrow[i] != nullptr) {
          const float* const src = xrow[i] + k0 + (tc8 * 8U);
          float4 v0;
          float4 v1;
          if (x_aligned16[i]) {
            v0 = __ldg(reinterpret_cast<const float4*>(src));
            v1 = __ldg(reinterpret_cast<const float4*>(src + 4U));
          } else {
            v0 = make_float4(__ldg(src), __ldg(src + 1), __ldg(src + 2), __ldg(src + 3));
            v1 = make_float4(__ldg(src + 4), __ldg(src + 5), __ldg(src + 6), __ldg(src + 7));
          }
          *reinterpret_cast<uint4*>(a_dst) =
              make_uint4(PackPair<__nv_bfloat16>(v0.x, v0.y), PackPair<__nv_bfloat16>(v0.z, v0.w),
                         PackPair<__nv_bfloat16>(v1.x, v1.y), PackPair<__nv_bfloat16>(v1.z, v1.w));
        } else {
          *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
        }
      }
    };

    float c[kMt][kNt][4];
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
        for (int l = 0; l < 4; ++l) c[mt][nt][l] = 0.0f;

    issue_stage(0, 0);
    Bf16CpAsyncWait0();
    __syncthreads();

    for (std::uint32_t st = 0; st < steps; ++st) {
      const int cur = static_cast<int>(st & 1U);
      if (st + 1U < steps) {
        issue_stage(st + 1U, cur ^ 1);
      }
#pragma unroll
      for (int kk = 0; kk < kBK; kk += 16) {
        std::uint32_t af[kMt][4];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          LdMatrix4(af[mt], as[cur] + a_ld + (mt * 16 * kStride) + kk);
        }
#pragma unroll
        for (int np = 0; np < kNt / 2; ++np) {
          std::uint32_t bf[4];
          LdMatrix4(bf, bs[cur] + b_ld + (np * 16 * kStride) + kk);
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            Mma<__nv_bfloat16>(c[mt][2 * np], af[mt], bf[0], bf[1]);
            Mma<__nv_bfloat16>(c[mt][(2 * np) + 1], af[mt], bf[2], bf[3]);
          }
        }
      }
      if (st + 1U < steps) {
        Bf16CpAsyncWait0();
      }
      __syncthreads();
    }

    auto put_pair = [&](std::uint32_t r, std::uint32_t col, float v0, float v1) {
      const std::uint32_t m = m0 + r;
      const std::uint32_t n = n0 + col;
      if (m >= end || n >= a.outputs) return;
      std::uint32_t out = m;
      if (a.pair_out != nullptr) {
        const std::int32_t po = __ldg(a.pair_out + m);
        if (po < 0) return;
        out = static_cast<std::uint32_t>(po);
      }
      if (out >= a.y_rows) return;
      float* const dst = a.y + (static_cast<std::uint64_t>(out) * a.y_stride) + n;
      if ((n + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
      } else {
        dst[0] = v0;
        if (n + 1U < a.outputs) dst[1] = v1;
      }
    };

#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t r = (wm * kWm) + (static_cast<std::uint32_t>(mt) * 16U) + g;
        const std::uint32_t col = (wn * kWn) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        put_pair(r, col, c[mt][nt][0], c[mt][nt][1]);
        put_pair(r + 8U, col, c[mt][nt][2], c[mt][nt][3]);
      }
    }
  }
#else
  (void)a;
#endif
}

bool Bf16MmaDevice() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return false;
  static std::atomic<int> supported[64] = {};  // 0 unknown, 1 yes, -1 no
  int v = supported[device].load(std::memory_order_relaxed);
  if (v == 0) {
    v = ::llmp::kernels::device::HasFeatures(device, execution::kBf16Mma) ? 1 : -1;
    supported[device].store(v, std::memory_order_relaxed);
  }
  return v > 0;
}

Status LaunchBf16Grouped(const Args& a, Stream stream) {
  const bool grouped_vec =
      a.rows >= 1 && a.rows <= 4 &&
      (a.grouped_vector || (a.rows <= GroupedVectorRowsOf<Bf16Dense>(a.w.k) && VectorOutsDevice()));
  if (!grouped_vec && a.tile_rows == 64 && a.tile_form != 1U && a.w.k >= 32U &&
      (a.w.k % 32U) == 0U && a.experts_count > 0U && Bf16MmaDevice() && VectorOutsDevice()) {
    auto* const s = static_cast<cudaStream_t>(stream);
    const dim3 grid(Blocks(a.outputs, 128U), a.experts_count);
    if (a.pairs >= static_cast<std::uint64_t>(a.experts_count) * 48ULL) {
      Bf16GroupedPipeKernel<128><<<grid, 256, 0, s>>>(a);
      return Launched("llmp.decode.grouped");
    }
    Bf16GroupedPipeKernel<64><<<grid, 256, 0, s>>>(a);
    return Launched("llmp.decode.grouped");
  }
  return LaunchGrouped<Bf16Dense>(a, stream);
}

constexpr DecoderKernels MakeBf16Kernels() {
  DecoderKernels k = KernelsOf<Bf16Dense>();
  k.by_template[static_cast<int>(Template::kGrouped)] = &LaunchBf16Grouped;
  return k;
}

constexpr DecoderKernels kBf16 = MakeBf16Kernels();
constexpr DecoderKernels kF16 = KernelsOf<F16Dense>();

}  // namespace

const DecoderKernels* DenseKernels(DecoderId id) {
  switch (id) {
    case DecoderId::kBf16Dense:
      return &kBf16;
    case DecoderId::kF16Dense:
      return &kF16;
    default:
      return nullptr;
  }
}

}  // namespace llmp::kernels::decode
