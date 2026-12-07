// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Pre-Blackwell (sm_80..89) software NVFP4 and pre-Ada (sm_80..88) software
// E4M3 FP8 decode GEMV and Tensor-Core prefill kernels. Compiled as a
// standalone TU (no generic KernelsOf<> instantiations) and guarded to
// pre-Blackwell / pre-Ada device architectures so sm_121a is untouched.

#include "kernels/decode/sm86_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/operand.h"

namespace llmp::kernels::decode {
namespace {

inline constexpr std::uint32_t kStagedRows = 128U;
inline constexpr int kCoopXTileK = 1024;
[[maybe_unused]] inline constexpr int kCoopXTileVec4 = kCoopXTileK / 4;  // 256
inline constexpr std::uint64_t kCoopXBytes = 4ULL * kCoopXTileK * sizeof(float);
[[maybe_unused]] inline constexpr std::uint64_t kSm86ColdWeightBytes = 4ULL << 20U;
inline constexpr std::uint64_t kSm86MaxStagedScaleBytes = 16384U;

inline std::uint32_t Blocks(std::uint32_t n, std::uint32_t step) {
  return (n + step - 1U) / step;
}

inline int QueryDeviceArch() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return 0;
  static std::atomic<int> arch[64] = {};
  int v = arch[device].load(std::memory_order_relaxed);
  if (v == 0) {
    int major = 0, minor = 0;
    v = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
         cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess)
            ? (major * 10) + minor
            : -1;
    arch[device].store(v, std::memory_order_relaxed);
  }
  return v > 0 ? v : 0;
}

inline std::uint64_t QueryBlockSharedBytes() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return 0;
  static std::atomic<std::int64_t> bytes[64] = {};
  std::int64_t b = bytes[device].load(std::memory_order_relaxed);
  if (b == 0) {
    int val = 0;
    b = (cudaDeviceGetAttribute(&val, cudaDevAttrMaxSharedMemoryPerBlock, device) == cudaSuccess &&
         val > 0)
            ? val
            : -1;
    bytes[device].store(b, std::memory_order_relaxed);
  }
  return b > 0 ? static_cast<std::uint64_t>(b) : 0U;
}

inline int QueryDeviceSms() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return 0;
  static std::atomic<int> sms[64] = {};
  int v = sms[device].load(std::memory_order_relaxed);
  if (v == 0) {
    int val = 0;
    v = (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
         val > 0)
            ? val
            : -1;
    sms[device].store(v, std::memory_order_relaxed);
  }
  return v > 0 ? v : 0;
}

inline Status Launched(const char* what) {
  const cudaError_t err = cudaPeekAtLastError();
  if (err != cudaSuccess) {
    return std::unexpected(std::string(what) + ": " + cudaGetErrorString(err));
  }
  return {};
}

template <typename KernelFn>
inline bool KernelImageVersionInRange(KernelFn fn, int min_version, int max_exclusive) {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int effective_version = attr.ptxVersion > 0 ? attr.ptxVersion : attr.binaryVersion;
  return effective_version >= min_version && effective_version < max_exclusive;
}

template <typename KernelFn>
inline bool KernelImageVersionAtLeast(KernelFn fn, int required_version) {
  return KernelImageVersionInRange(fn, required_version, 10000);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
[[maybe_unused]] inline constexpr std::uint32_t kFp16x2SignMask = (0x80U << 24U) | (0x80U << 8U);

__device__ __forceinline__ float RowScale(const Operand& p, std::uint32_t row) {
  if (p.tensor_scale == nullptr) return 1.0f;
  return p.rows_per_scale > 0U ? __ldg(p.tensor_scale + (row / p.rows_per_scale))
                               : __ldg(p.tensor_scale);
}

__device__ __forceinline__ float Sm86Silu(float g) { return g / (1.0f + expf(-g)); }

__device__ __forceinline__ float Sm86Glu(std::uint8_t kind, float g, float u, float limit) {
  switch (kind) {
    case 1:
      return 0.5f * g * (1.0f + erff(g * 0.70710678118654752f)) * u;
    case 2:
      return 0.5f * g * (1.0f + tanhf(0.79788456080286536f * (g + (0.044715f * g * g * g)))) * u;
    case 3: {
      const float gc = fminf(g, limit);
      const float uc = fminf(fmaxf(u, -limit), limit);
      return Sm86Silu(gc) * uc;
    }
    default:
      return Sm86Silu(g) * u;
  }
}

__host__ __device__ constexpr std::uint32_t PackNibbles4(std::uint32_t n0, std::uint32_t n1,
                                                         std::uint32_t n2, std::uint32_t n3) {
  return n0 | (n1 << 4U) | (n2 << 8U) | (n3 << 12U);
}

__host__ __device__ constexpr std::uint32_t NvBf16PackBytes4(std::uint32_t b0, std::uint32_t b1,
                                                             std::uint32_t b2, std::uint32_t b3) {
  return b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
}

inline constexpr std::uint32_t kNvBf16E2m1Lo0 = NvBf16PackBytes4(0x00U, 0x00U, 0x80U, 0xC0U);
inline constexpr std::uint32_t kNvBf16E2m1Lo1 = NvBf16PackBytes4(0x00U, 0x40U, 0x80U, 0xC0U);
inline constexpr std::uint32_t kNvBf16E2m1Hi0 = NvBf16PackBytes4(0x00U, 0x3FU, 0x3FU, 0x3FU);
inline constexpr std::uint32_t kNvBf16E2m1Hi1 = NvBf16PackBytes4(0x40U, 0x40U, 0x40U, 0x40U);
inline constexpr std::uint32_t kNvBf16SignHiMask = 0x80U << 24U;
inline constexpr std::uint32_t kNvBf16Hi16Mask = 0xFFFFU << 16U;
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(LLMP_PRECISION_E2M1_CVT)
inline constexpr std::uint32_t kUe4m3x2SignMask = (0x80U << 8U) | 0x80U;

__device__ __forceinline__ uint4 Sm86LoadStream128(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ std::uint32_t SwizzleX4(std::uint32_t f4) {
  return f4 ^ ((f4 >> 3U) & 3U);
}

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
  }
  return v;
}

// Every E2M1 nibble n is bit-exactly 2^14 * f16(((n & 8) << 12) | ((n & 7) << 9)),
// including +/-0.0 and subnormal +/-0.5. Unpacks 8 nibbles once in 12 integer ops
// and widens to exact F32 so all Cols share the unpacked weights.
inline constexpr std::uint32_t kFp16x2E2m1MagMask = (0x0EU << 24U) | (0x0EU << 8U);

__device__ __forceinline__ void UnpackE2m1Word8(std::uint32_t w, float (&out)[8]) {
  const std::uint32_t u04 = ((w << 12U) & kFp16x2SignMask) | ((w << 9U) & kFp16x2E2m1MagMask);
  const std::uint32_t u15 = ((w << 8U) & kFp16x2SignMask) | ((w << 5U) & kFp16x2E2m1MagMask);
  const std::uint32_t u26 = ((w << 4U) & kFp16x2SignMask) | ((w << 1U) & kFp16x2E2m1MagMask);
  const std::uint32_t u37 = (w & kFp16x2SignMask) | ((w >> 3U) & kFp16x2E2m1MagMask);
  __half2 h04, h15, h26, h37;
  std::memcpy(&h04, &u04, sizeof(h04));
  std::memcpy(&h15, &u15, sizeof(h15));
  std::memcpy(&h26, &u26, sizeof(h26));
  std::memcpy(&h37, &u37, sizeof(h37));
  const float2 f04 = __half22float2(h04);
  const float2 f15 = __half22float2(h15);
  const float2 f26 = __half22float2(h26);
  const float2 f37 = __half22float2(h37);
  out[0] = f04.x;
  out[1] = f15.x;
  out[2] = f26.x;
  out[3] = f37.x;
  out[4] = f04.y;
  out[5] = f15.y;
  out[6] = f26.y;
  out[7] = f37.y;
}

__device__ __forceinline__ float2 Ue4m3x2Scaled14(std::uint32_t sc16) {
  const std::uint32_t lo = sc16 & 0x7FU;
  const std::uint32_t hi = (sc16 >> 8U) & 0x7FU;
  if (((sc16 & kUe4m3x2SignMask) == 0U) && (lo != 0x7FU) && (hi != 0x7FU)) {
    const std::uint32_t u = (lo << 7U) | (hi << 23U);
    __half2 h2;
    std::memcpy(&h2, &u, sizeof(h2));
    const float2 f = __half22float2(h2);
    return make_float2(f.x * 4194304.0f, f.y * 4194304.0f);
  }
  return make_float2(Ue4m3(sc16 & 0xFFU) * 16384.0f, Ue4m3((sc16 >> 8U) & 0xFFU) * 16384.0f);
}

__device__ __forceinline__ float2 Ue4m3x2ToFloat2(std::uint32_t sc16) {
  const std::uint32_t lo = sc16 & 0x7FU;
  const std::uint32_t hi = (sc16 >> 8U) & 0x7FU;
  if (((sc16 & kUe4m3x2SignMask) == 0U) && (lo != 0x7FU) && (hi != 0x7FU)) {
    const std::uint32_t u = (lo << 7U) | (hi << 23U);
    __half2 h2;
    std::memcpy(&h2, &u, sizeof(h2));
    const float2 f = __half22float2(h2);
    return make_float2(f.x * 256.0f, f.y * 256.0f);
  }
  return make_float2(Ue4m3(sc16 & 0xFFU), Ue4m3((sc16 >> 8U) & 0xFFU));
}

__device__ __forceinline__ std::uint32_t Sm86PackF16x2(float lo, float hi) {
  const __half2 h2 = __float22half2_rn(make_float2(lo, hi));
  std::uint32_t out = 0U;
  std::memcpy(&out, &h2, sizeof(out));
  return out;
}

// Unpack nibbles (q, q+4) from an 8-nibble word u directly into exact
// 2^-14 * E2M1 FP16x2 in 4 integer ops (no LUT, no float conversion).
__device__ __forceinline__ std::uint32_t UnpackE2m1PairF16(std::uint32_t u, std::uint32_t q4) {
  const std::uint32_t s = u >> q4;
  return ((s << 12U) & kFp16x2SignMask) | ((s << 9U) & kFp16x2E2m1MagMask);
}

__device__ __forceinline__ void Sm86MmaF16F32(float (&d)[4], const std::uint32_t (&a)[4],
                                             std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

inline constexpr int kSm86F32ExpBias = 127;
inline constexpr std::uint32_t kSm86FastScaleMinBits =
    static_cast<std::uint32_t>(kSm86F32ExpBias - 24) << 23U;  // 2^-24
inline constexpr std::uint32_t kSm86FastScaleMaxBits =
    static_cast<std::uint32_t>(kSm86F32ExpBias + 10) << 23U;  // 2^10 (1024.0)
inline constexpr std::uint32_t kSm86F16PrescaleMinBits =
    static_cast<std::uint32_t>(kSm86F32ExpBias - 24) << 23U;  // 2^-24 (x2^10 -> 2^-14 normal FP16)
inline constexpr std::uint32_t kSm86F16PrescaleMaxBits =
    static_cast<std::uint32_t>(kSm86F32ExpBias + 5) << 23U;   // 32.0 (x2^10 -> 32768 normal FP16)
inline constexpr std::uint32_t kSm86F16UnscaledMinBits =
    static_cast<std::uint32_t>(kSm86F32ExpBias - 14) << 23U;  // 2^-14 (normal FP16 at scale 1.0)
inline constexpr std::uint32_t kSm86F16UnscaledMaxBits =
    static_cast<std::uint32_t>(kSm86F32ExpBias + 13) << 23U;  // 8192.0 (normal FP16 at scale 1.0)
inline constexpr std::uint32_t kSm86F32TinyBits =
    static_cast<std::uint32_t>(kSm86F32ExpBias - 45) << 23U;  // 2^-45 (0 < |x| < 2^-45 -> DD)
inline constexpr std::uint32_t kSm86F32HugeBits =
    static_cast<std::uint32_t>(kSm86F32ExpBias + 18) << 23U;  // 2^18 (> 2^18 or Inf/NaN -> DD)
inline constexpr float kSm86XPrescale = 1024.0f;              // 2^10: maps [2^-24, 32] -> [2^-14, 32768]
inline constexpr float kSm86XPrescaleInv = 9.765625e-4f;      // 2^-10

__device__ __forceinline__ bool Sm86IsNormalFastScale(float v) {
  // Exact 0.0f or |v| in [2^-24, 2^10]: covers all real NVFP4 models (typically
  // 1e-4..1e-2) while promoting extreme tensor scales (e.g. |ts| > 2^10, tiny
  // < 2^-24, or Inf/NaN) directly to 106-bit double-double.
  const std::uint32_t ax = __float_as_uint(v) & 0x7FFFFFFFU;
  return ax == 0U ||
         (ax - kSm86FastScaleMinBits) <= (kSm86FastScaleMaxBits - kSm86FastScaleMinBits);
}

__device__ __forceinline__ bool Sm86ElemSafePrescaled(float v) {
  // Exact 0.0f or |v| in [2^-24, 32.0]: multiplying by 2^10 maps this entire
  // range into [2^-14, 32768] (strictly normal FP16, full 10-bit significand,
  // zero FP16 subnormal rounding loss).
  const std::uint32_t ax = __float_as_uint(v) & 0x7FFFFFFFU;
  return ax == 0U ||
         (ax - kSm86F16PrescaleMinBits) <= (kSm86F16PrescaleMaxBits - kSm86F16PrescaleMinBits);
}

__device__ __forceinline__ bool Sm86ElemSafeUnscaled(float v) {
  // Exact 0.0f or |v| in [2^-14, 8192.0]: strictly normal FP16 at scale 1.0,
  // keeping > 8192 outliers (e.g. +/-16384) isolated in double-double so large
  // cancelling terms never swamp small F32 MMA remainders.
  const std::uint32_t ax = __float_as_uint(v) & 0x7FFFFFFFU;
  return ax == 0U ||
         (ax - kSm86F16UnscaledMinBits) <= (kSm86F16UnscaledMaxBits - kSm86F16UnscaledMinBits);
}

__device__ __forceinline__ bool Sm86ElemSafeUnscaledSmall(float v) {
  // Exact 0.0f or |v| in [2^-14, 32.0]: safe unscaled FP16 without needing a
  // residual check (values in (32, 8192] may record a bonus F32-FP16 residual).
  const std::uint32_t ax = __float_as_uint(v) & 0x7FFFFFFFU;
  return ax == 0U ||
         (ax - kSm86F16UnscaledMinBits) <= (kSm86F16PrescaleMaxBits - kSm86F16UnscaledMinBits);
}

__device__ __forceinline__ bool Sm86ElemWholeF64(float v) {
  // True when |v| > 2^18, !isfinite(v) (Inf/NaN), or 0 < |v| < 2^-45: requires
  // whole-row 106-bit double-double to preserve cross-tile cancellation,
  // subnormal sums, and avoid intermediate F32 overflow/underflow.
  const std::uint32_t ax = __float_as_uint(v) & 0x7FFFFFFFU;
  return ax > kSm86F32HugeBits || (ax != 0U && ax < kSm86F32TinyBits);
}

// 106-bit IEEE-754 double-double (TwoSum + FMA TwoProd) for exact cancellation
// across up to 106 bits of exponent spread (e.g. [+2^61, 1, -2^61] or
// [+2^55, -2^55, 1] regardless of block/warp order).
struct Sm86Dd {
  double hi;
  double lo;
};

__device__ __forceinline__ Sm86Dd Sm86TwoSum(double a, double b) {
  const double s = __dadd_rn(a, b);
  if (!isfinite(s)) return {s, 0.0};
  const double v = __dsub_rn(s, a);
  const double e = __dadd_rn(__dsub_rn(a, __dsub_rn(s, v)), __dsub_rn(b, v));
  return {s, e};
}

__device__ __forceinline__ Sm86Dd Sm86TwoProd(double a, double b) {
  const double p = __dmul_rn(a, b);
  if (!isfinite(p)) return {p, 0.0};
  return {p, fma(a, b, -p)};
}

__device__ __forceinline__ Sm86Dd Sm86DdAdd(Sm86Dd a, Sm86Dd b) {
  const Sm86Dd s = Sm86TwoSum(a.hi, b.hi);
  if (!isfinite(s.hi)) return s;
  const Sm86Dd t = Sm86TwoSum(a.lo, b.lo);
  const double c = __dadd_rn(s.lo, t.hi);
  const Sm86Dd v = Sm86TwoSum(s.hi, c);
  return Sm86TwoSum(v.hi, __dadd_rn(t.lo, v.lo));
}

__device__ __forceinline__ Sm86Dd Sm86DdAddProd(Sm86Dd acc, double a, double b) {
  return Sm86DdAdd(acc, Sm86TwoProd(a, b));
}

__device__ __forceinline__ float Sm86DdToFloat(Sm86Dd a) {
  return static_cast<float>(__dadd_rn(a.hi, a.lo));
}

// Accumulate isolated exceptional activations (0 < n_exc <= kMaxExcept) for one
// K-tile directly from warp-resident weight/scale registers (zero global memory
// loads, zero L2 misses, zero scale-atom offset math). Uses 53-bit binary64
// when >= 2 exceptions land in a warp (keeping SASS compact while staying exact
// across 52-bit spreads), and unconditionally updates peak_lane so > 53-bit or
// cross-tile/cross-warp cancellations trigger __noinline__ Sm86RepairOutputsDD
// in full 106-bit double-double.
// Note: ts0/ts1 are un-folded RowScale(op, r) and s0_cur/s1_cur carry 2^14, so
// (sc * 2^-14) * ts == Ue4m3 * ts exactly.
template <int Regions, int kWarpsK>
__device__ __forceinline__ void Sm86AccumTileExcept(
    std::uint32_t q, std::uint32_t wk, int n_exc, const std::uint16_t* exc_mk, const float* exc_x,
    const uint4 (&w0_cur)[Regions], const uint4 (&w1_cur)[Regions],
    const float2 (&s0_cur)[Regions], const float2 (&s1_cur)[Regions],
    const float (&ts0)[Regions], const float (&ts1)[Regions], float (&acc)[Regions][4],
    float* peak_lane, bool& local_track_peak) {
  int warp_exc = 0;
  int single_e = 0;
  if constexpr (kWarpsK > 1) {
#pragma unroll 1
    for (int e = 0; e < n_exc; ++e) {
      if (((exc_mk[e] & 0x3FFU) >> 7U) == wk) {
        single_e = e;
        ++warp_exc;
      }
    }
    if (warp_exc == 0) return;
  } else {
    warp_exc = n_exc;
    single_e = 0;
  }

  const std::uint32_t m0 = q * 2U;
  const std::uint32_t m1 = m0 + 1U;
  constexpr float kInvTwo14 = 1.0f / 16384.0f;

  // Fast path: a single exception in this warp cannot cancel against another
  // exception in the same tile, so one FP32 FMA suffices; unconditionally
  // record peak_lane so cross-warp / cross-tile cancellation is always caught.
  if (warp_exc == 1) {
    const std::uint32_t mk = exc_mk[single_e];
    const std::uint32_t ek = mk & 0x3FFU;
    const std::uint32_t em = mk >> 10U;
    const float xv = exc_x[single_e];
    const std::uint32_t ek_in_warp = ek & 127U;
    const int h = static_cast<int>(ek_in_warp >> 5U);
    const std::uint32_t word_idx = (ek_in_warp >> 3U) & 3U;
    const std::uint32_t nib_shift = (ek_in_warp & 7U) << 2U;
    const bool hi_blk = (ek_in_warp & 16U) != 0U;
    const bool match_m0 = (em == m0);
    const bool match_m1 = (em == m1);
#pragma unroll
    for (int reg = 0; reg < Regions; ++reg) {
      const std::uint32_t raw0 = (word_idx == 0U)   ? w0_cur[reg].x
                                 : (word_idx == 1U) ? w0_cur[reg].y
                                 : (word_idx == 2U) ? w0_cur[reg].z
                                                    : w0_cur[reg].w;
      const std::uint32_t raw1 = (word_idx == 0U)   ? w1_cur[reg].x
                                 : (word_idx == 1U) ? w1_cur[reg].y
                                 : (word_idx == 2U) ? w1_cur[reg].z
                                                    : w1_cur[reg].w;
      const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, raw0, h, 4);
      const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, raw1, h, 4);
      const float sc0 = __shfl_sync(0xFFFFFFFFU, hi_blk ? s0_cur[reg].y : s0_cur[reg].x, h, 4);
      const float sc1 = __shfl_sync(0xFFFFFFFFU, hi_blk ? s1_cur[reg].y : s1_cur[reg].x, h, 4);
      if (match_m0 || match_m1) {
        const float p0 = ((E2m1((u0 >> nib_shift) & 0xFU) * sc0) * kInvTwo14) * ts0[reg];
        const float p1 = ((E2m1((u1 >> nib_shift) & 0xFU) * sc1) * kInvTwo14) * ts1[reg];
        const int base = reg * 4;
        const bool track = (fabsf(xv) > 32.0f);
        if (match_m1) {
          const float t0 = p0 * xv;
          acc[reg][1] = fmaf(p0, xv, acc[reg][1]);
          const float t1 = p1 * xv;
          acc[reg][3] = fmaf(p1, xv, acc[reg][3]);
          if (track || fabsf(t0) > 256.0f || fabsf(t1) > 256.0f) {
            local_track_peak = true;
            peak_lane[base + 1] = fmaxf(peak_lane[base + 1], fmaxf(fabsf(t0), fabsf(acc[reg][1])));
            peak_lane[base + 3] = fmaxf(peak_lane[base + 3], fmaxf(fabsf(t1), fabsf(acc[reg][3])));
          }
        } else {
          const float t0 = p0 * xv;
          acc[reg][0] = fmaf(p0, xv, acc[reg][0]);
          const float t1 = p1 * xv;
          acc[reg][2] = fmaf(p1, xv, acc[reg][2]);
          if (track || fabsf(t0) > 256.0f || fabsf(t1) > 256.0f) {
            local_track_peak = true;
            peak_lane[base + 0] = fmaxf(peak_lane[base + 0], fmaxf(fabsf(t0), fabsf(acc[reg][0])));
            peak_lane[base + 2] = fmaxf(peak_lane[base + 2], fmaxf(fabsf(t1), fabsf(acc[reg][2])));
          }
        }
      }
    }
    return;
  }

  // Process one region at a time in 53-bit binary64 (4 double accumulators = 8
  // regs, matching the register budget of the main loop's prefetched weights)
  // in a single pass over n_exc per region, keeping all 24 kernel
  // instantiations at 0 spills and avoiding 106-bit DD SASS bloat in the hot
  // kernel. Any > 53-bit cancellation still records peak_lane and is repaired
  // in 106-bit DD by __noinline__ Sm86RepairOutputsDD.
#pragma unroll
  for (int reg = 0; reg < Regions; ++reg) {
    const int base = reg * 4;
    double exc[4] = {0.0, 0.0, 0.0, 0.0};
    bool any_m0 = false;
    bool any_m1 = false;
#pragma unroll 1
    for (int e = 0; e < n_exc; ++e) {
      const std::uint32_t mk = exc_mk[e];
      const std::uint32_t ek = mk & 0x3FFU;
      if constexpr (kWarpsK > 1) {
        if ((ek >> 7U) != wk) continue;
      }
      const std::uint32_t em = mk >> 10U;
      const float xv = exc_x[e];
      const std::uint32_t ek_in_warp = ek & 127U;
      const int h = static_cast<int>(ek_in_warp >> 5U);
      const std::uint32_t word_idx = (ek_in_warp >> 3U) & 3U;
      const std::uint32_t nib_shift = (ek_in_warp & 7U) << 2U;
      const bool hi_blk = (ek_in_warp & 16U) != 0U;
      const std::uint32_t raw0 = (word_idx == 0U)   ? w0_cur[reg].x
                                 : (word_idx == 1U) ? w0_cur[reg].y
                                 : (word_idx == 2U) ? w0_cur[reg].z
                                                    : w0_cur[reg].w;
      const std::uint32_t raw1 = (word_idx == 0U)   ? w1_cur[reg].x
                                 : (word_idx == 1U) ? w1_cur[reg].y
                                 : (word_idx == 2U) ? w1_cur[reg].z
                                                    : w1_cur[reg].w;
      const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, raw0, h, 4);
      const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, raw1, h, 4);
      const float sc0 = __shfl_sync(0xFFFFFFFFU, hi_blk ? s0_cur[reg].y : s0_cur[reg].x, h, 4);
      const float sc1 = __shfl_sync(0xFFFFFFFFU, hi_blk ? s1_cur[reg].y : s1_cur[reg].x, h, 4);
      const bool match_m0 = (em == m0);
      const bool match_m1 = (em == m1);
      if (match_m0 || match_m1) {
        const double wts0 =
            static_cast<double>((E2m1((u0 >> nib_shift) & 0xFU) * sc0) * kInvTwo14) *
            static_cast<double>(ts0[reg]);
        const double wts1 =
            static_cast<double>((E2m1((u1 >> nib_shift) & 0xFU) * sc1) * kInvTwo14) *
            static_cast<double>(ts1[reg]);
        const double xd = static_cast<double>(xv);
        const float at0 = fabsf(static_cast<float>(wts0 * xd));
        const float at1 = fabsf(static_cast<float>(wts1 * xd));
        const bool track = (fabsf(xv) > 32.0f || at0 > 256.0f || at1 > 256.0f);
        if (match_m1) {
          any_m1 = true;
          if (track) {
            local_track_peak = true;
            peak_lane[base + 1] = fmaxf(peak_lane[base + 1], at0);
            peak_lane[base + 3] = fmaxf(peak_lane[base + 3], at1);
          }
          exc[1] = fma(wts0, xd, exc[1]);
          exc[3] = fma(wts1, xd, exc[3]);
        } else {
          any_m0 = true;
          if (track) {
            local_track_peak = true;
            peak_lane[base + 0] = fmaxf(peak_lane[base + 0], at0);
            peak_lane[base + 2] = fmaxf(peak_lane[base + 2], at1);
          }
          exc[0] = fma(wts0, xd, exc[0]);
          exc[2] = fma(wts1, xd, exc[2]);
        }
      }
    }
    if (any_m0) {
      acc[reg][0] = static_cast<float>(exc[0] + static_cast<double>(acc[reg][0]));
      acc[reg][2] = static_cast<float>(exc[2] + static_cast<double>(acc[reg][2]));
      if (local_track_peak || fabsf(acc[reg][0]) > 256.0f || fabsf(acc[reg][2]) > 256.0f) {
        local_track_peak = true;
        peak_lane[base + 0] = fmaxf(peak_lane[base + 0], fabsf(acc[reg][0]));
        peak_lane[base + 2] = fmaxf(peak_lane[base + 2], fabsf(acc[reg][2]));
      }
    }
    if (any_m1) {
      acc[reg][1] = static_cast<float>(exc[1] + static_cast<double>(acc[reg][1]));
      acc[reg][3] = static_cast<float>(exc[3] + static_cast<double>(acc[reg][3]));
      if (local_track_peak || fabsf(acc[reg][1]) > 256.0f || fabsf(acc[reg][3]) > 256.0f) {
        local_track_peak = true;
        peak_lane[base + 1] = fmaxf(peak_lane[base + 1], fabsf(acc[reg][1]));
        peak_lane[base + 3] = fmaxf(peak_lane[base + 3], fabsf(acc[reg][3]));
      }
    }
  }
}

// Per-output CTA-cooperative 106-bit double-double repair for
// Nvfp4Sm86SmallMMmaKernel when one or more outputs trigger the F32
// cancellation guard. All 128 threads cooperate across K on each triggered
// (col, m) dot product so repairing a single output takes ~1-2 us instead of
// recomputing the entire CTA.
template <bool kAtoms, int Regions, std::uint32_t kTileOut>
__device__ __noinline__ void Sm86RepairOutputsDD(const Args a, std::uint32_t col_base,
                                                 const std::uint32_t* repair_mask,
                                                 Sm86Dd* warp_red) {
  constexpr std::uint32_t kThreads = 128U;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t k_blocks = a.w.k / kNvfp4Block;

#pragma unroll 1
  for (std::uint32_t c_local = 0U; c_local < kTileOut; ++c_local) {
    std::uint32_t mask = repair_mask[c_local];
    if (mask == 0U) continue;
    const std::uint32_t col = col_base + c_local;
    if (col >= a.outputs) break;
    while (mask != 0U) {
      const std::uint32_t m = static_cast<std::uint32_t>(__ffs(static_cast<int>(mask)) - 1);
      mask &= (mask - 1U);
      const float* const x_row = a.x + (static_cast<std::uint64_t>(m) * a.x_stride);

#pragma unroll
      for (int reg = 0; reg < Regions; ++reg) {
        const Operand& op = (reg == 0) ? a.w : a.w2;
        const std::uint32_t first = (reg == 0) ? a.first : a.first2;
        const std::uint32_t r = first + col;
        const std::uint8_t* const w_row =
            op.data + (static_cast<std::uint64_t>(r) * op.row_bytes);
        const double ts_d = static_cast<double>(RowScale(op, r));
        Sm86Dd local_sum = {0.0, 0.0};
        for (std::uint32_t blk = tid; blk < k_blocks; blk += kThreads) {
          const uint2 wu = __ldg(reinterpret_cast<const uint2*>(
              w_row + (static_cast<std::uint64_t>(blk) * 8U)));
          const std::uint8_t sc_b =
              kAtoms ? __ldg(op.scales + AtomOffset(r, blk, k_blocks))
                     : __ldg(op.scales + (static_cast<std::uint64_t>(r) * k_blocks) + blk);
          const double s = static_cast<double>(Ue4m3(sc_b)) * ts_d;
          const std::uint32_t kb = blk * 16U;
#pragma unroll 1
          for (int idx = 0; idx < 16; ++idx) {
            const std::uint32_t shift = static_cast<std::uint32_t>(idx & 7) * 4U;
            const std::uint32_t ww = (idx < 8) ? wu.x : wu.y;
            const float wf = E2m1((ww >> shift) & 0xFU);
            const float xv = __ldg(x_row + kb + static_cast<std::uint32_t>(idx));
            if (wf != 0.0f || !isfinite(xv)) {
              local_sum = Sm86DdAddProd(local_sum, static_cast<double>(wf) * s,
                                        static_cast<double>(xv));
            }
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const Sm86Dd other = {__shfl_down_sync(0xFFFFFFFFU, local_sum.hi, off),
                                __shfl_down_sync(0xFFFFFFFFU, local_sum.lo, off)};
          local_sum = Sm86DdAdd(local_sum, other);
        }
        if (lane == 0U) {
          warp_red[(static_cast<std::uint32_t>(reg) * 4U) + warp] = local_sum;
        }
      }
      __syncthreads();
      if (tid == 0U) {
        float sum[Regions];
#pragma unroll
        for (int reg = 0; reg < Regions; ++reg) {
          const std::uint32_t base = static_cast<std::uint32_t>(reg) * 4U;
          Sm86Dd total = Sm86DdAdd(warp_red[base + 0U], warp_red[base + 1U]);
          total = Sm86DdAdd(total, warp_red[base + 2U]);
          total = Sm86DdAdd(total, warp_red[base + 3U]);
          sum[reg] = Sm86DdToFloat(total);
        }
        if constexpr (Regions == 2) {
          a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + col] =
              Sm86Glu(a.glu, sum[0], sum[1], a.limit);
        } else {
          float out = sum[0];
          if (a.c != nullptr) {
            out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(m) * a.c_stride) + col]);
          }
          if (a.relu2) {
            out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
          }
          a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + col] = out;
        }
      }
      __syncthreads();
    }
  }
}

// Whole-K 106-bit double-double fallback for Nvfp4Sm86SmallMMmaKernel when any
// activation is huge/tiny/non-finite (|x| > 2^18, 0 < |x| < 2^-45, or Inf/NaN),
// any tensor scale leaves {0} U [2^-24, 2^10], or a tile overflows the 64-entry
// exception buffer in both prescaled and unscaled modes. Accumulates the entire
// K-dimension (including any kWarpsK > 1 CTA reduction) in 106-bit double-double
// so extreme cancellations (up to 106 bits, e.g. [+2^61, 1, -2^61]) and
// subnormal/overflow products remain exact regardless of block/warp order.
template <bool kAtoms, int Regions, int kWarpsN, int kWarpsK>
__device__ __noinline__ void Sm86FallbackWholeRowDD(const Args a, void* smem) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t wn = warp % static_cast<std::uint32_t>(kWarpsN);
  const std::uint32_t wk = warp / static_cast<std::uint32_t>(kWarpsN);
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;
  const std::uint32_t n0 = (blockIdx.x * (static_cast<std::uint32_t>(kWarpsN) * 16U)) + (wn * 16U);
  const std::uint32_t max_o = a.outputs - 1U;
  const std::uint32_t k_blocks = a.w.k / kNvfp4Block;
  const std::uint32_t m0 = q * 2U;
  const std::uint32_t m1 = m0 + 1U;
  const bool m0_valid = m0 < a.rows;
  const bool m1_valid = m1 < a.rows;
  const float* const x_m0 =
      m0_valid ? (a.x + (static_cast<std::uint64_t>(m0) * a.x_stride)) : nullptr;
  const float* const x_m1 =
      m1_valid ? (a.x + (static_cast<std::uint64_t>(m1) * a.x_stride)) : nullptr;

  const auto write_out = [&](std::uint32_t col, std::uint32_t m, float v0, float v1_glu) {
    if (col >= a.outputs || m >= a.rows) return;
    if constexpr (Regions == 2) {
      a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + col] =
          Sm86Glu(a.glu, v0, v1_glu, a.limit);
    } else {
      float out = v0;
      if (a.c != nullptr) {
        out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(m) * a.c_stride) + col]);
      }
      if (a.relu2) {
        out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
      }
      a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + col] = out;
    }
  };

  const std::uint32_t col0 = n0 + g;
  const std::uint32_t col1 = n0 + g + 8U;
  float reg0_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
  for (int reg = 0; reg < Regions; ++reg) {
    Sm86Dd d_acc[4] = {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};
    const Operand& op = (reg == 0) ? a.w : a.w2;
    const std::uint32_t first = (reg == 0) ? a.first : a.first2;
    const std::uint32_t r0 = first + min(n0 + g, max_o);
    const std::uint32_t r1 = first + min(n0 + g + 8U, max_o);
    const std::uint8_t* const w0_row = op.data + (static_cast<std::uint64_t>(r0) * op.row_bytes);
    const std::uint8_t* const w1_row = op.data + (static_cast<std::uint64_t>(r1) * op.row_bytes);
    const double ts0_d = static_cast<double>(RowScale(op, r0));
    const double ts1_d = static_cast<double>(RowScale(op, r1));

    for (std::uint32_t blk = wk; blk < k_blocks; blk += static_cast<std::uint32_t>(kWarpsK)) {
      const uint2 w0_u = __ldg(reinterpret_cast<const uint2*>(
          w0_row + (static_cast<std::uint64_t>(blk) * 8U)));
      const uint2 w1_u = __ldg(reinterpret_cast<const uint2*>(
          w1_row + (static_cast<std::uint64_t>(blk) * 8U)));
      std::uint8_t sc0_b = 0U;
      std::uint8_t sc1_b = 0U;
      if constexpr (kAtoms) {
        sc0_b = __ldg(op.scales + AtomOffset(r0, blk, k_blocks));
        sc1_b = __ldg(op.scales + AtomOffset(r1, blk, k_blocks));
      } else {
        sc0_b = __ldg(op.scales + (static_cast<std::uint64_t>(r0) * k_blocks) + blk);
        sc1_b = __ldg(op.scales + (static_cast<std::uint64_t>(r1) * k_blocks) + blk);
      }
      const double s0 = static_cast<double>(Ue4m3(sc0_b)) * ts0_d;
      const double s1 = static_cast<double>(Ue4m3(sc1_b)) * ts1_d;
      const std::uint32_t kb = blk * 16U;
#pragma unroll 1
      for (int idx = 0; idx < 16; ++idx) {
        const std::uint32_t shift = static_cast<std::uint32_t>(idx & 7) * 4U;
        const std::uint32_t ww0 = (idx < 8) ? w0_u.x : w0_u.y;
        const std::uint32_t ww1 = (idx < 8) ? w1_u.x : w1_u.y;
        const float w0_f = E2m1((ww0 >> shift) & 0xFU);
        const float w1_f = E2m1((ww1 >> shift) & 0xFU);
        if (m0_valid) {
          const float x0 = __ldg(x_m0 + kb + static_cast<std::uint32_t>(idx));
          if (w0_f != 0.0f || !isfinite(x0)) {
            d_acc[0] = Sm86DdAddProd(d_acc[0], static_cast<double>(w0_f) * s0,
                                     static_cast<double>(x0));
          }
          if (w1_f != 0.0f || !isfinite(x0)) {
            d_acc[2] = Sm86DdAddProd(d_acc[2], static_cast<double>(w1_f) * s1,
                                     static_cast<double>(x0));
          }
        }
        if (m1_valid) {
          const float x1 = __ldg(x_m1 + kb + static_cast<std::uint32_t>(idx));
          if (w0_f != 0.0f || !isfinite(x1)) {
            d_acc[1] = Sm86DdAddProd(d_acc[1], static_cast<double>(w0_f) * s0,
                                     static_cast<double>(x1));
          }
          if (w1_f != 0.0f || !isfinite(x1)) {
            d_acc[3] = Sm86DdAddProd(d_acc[3], static_cast<double>(w1_f) * s1,
                                     static_cast<double>(x1));
          }
        }
      }
    }

    if constexpr (kWarpsK > 1) {
      __syncthreads();
      auto* const red = static_cast<Sm86Dd*>(smem);
      const std::uint32_t slot = ((wk * static_cast<std::uint32_t>(kWarpsN)) + wn) * 32U * 4U;
      Sm86Dd* const dst = red + slot + (lane * 4U);
      dst[0] = d_acc[0];
      dst[1] = d_acc[1];
      dst[2] = d_acc[2];
      dst[3] = d_acc[3];
      __syncthreads();
      if (wk == 0U) {
#pragma unroll
        for (int k_id = 1; k_id < kWarpsK; ++k_id) {
          const std::uint32_t src_slot =
              ((static_cast<std::uint32_t>(k_id) * static_cast<std::uint32_t>(kWarpsN)) + wn) *
              32U * 4U;
          const Sm86Dd* const src = red + src_slot + (lane * 4U);
          d_acc[0] = Sm86DdAdd(d_acc[0], src[0]);
          d_acc[1] = Sm86DdAdd(d_acc[1], src[1]);
          d_acc[2] = Sm86DdAdd(d_acc[2], src[2]);
          d_acc[3] = Sm86DdAdd(d_acc[3], src[3]);
        }
      }
    }

    if (wk == 0U) {
      if constexpr (Regions == 2) {
        if (reg == 0) {
          reg0_out[0] = Sm86DdToFloat(d_acc[0]);
          reg0_out[1] = Sm86DdToFloat(d_acc[1]);
          reg0_out[2] = Sm86DdToFloat(d_acc[2]);
          reg0_out[3] = Sm86DdToFloat(d_acc[3]);
        } else {
          write_out(col0, m0, reg0_out[0], Sm86DdToFloat(d_acc[0]));
          write_out(col0, m1, reg0_out[1], Sm86DdToFloat(d_acc[1]));
          write_out(col1, m0, reg0_out[2], Sm86DdToFloat(d_acc[2]));
          write_out(col1, m1, reg0_out[3], Sm86DdToFloat(d_acc[3]));
        }
      } else {
        write_out(col0, m0, Sm86DdToFloat(d_acc[0]), 0.0f);
        write_out(col0, m1, Sm86DdToFloat(d_acc[1]), 0.0f);
        write_out(col1, m0, Sm86DdToFloat(d_acc[2]), 0.0f);
        write_out(col1, m1, Sm86DdToFloat(d_acc[3]), 0.0f);
      }
    }
  }
}
#endif

enum class Nvfp4ScaleMode { kSplit, kAtomsStaged, kAtomsUnstaged };

// Software NVFP4 GEMV (Regions=1) and fused Gate+Up GLU GEMV (Regions=2) for
// sm_80..89 (no hardware cvt.e2m1x2):
// - Shares each input float4 load across Regions * Outs weight rows per warp.
// - Uses 16B coalesced uint4 loads (ld.global.cs for cold weights > 4 MiB so
//   weights never evict hot activations from L1/L2) with 2-stage register
//   double-buffering and a 15-op warp-register SHFL E2M1->F32 LUT unpack.
// - All 32 lanes of every active warp execute the K loop uniformly so SHFL LUT
//   lookups are deadlock-free for any K, and staged/unstaged scale-atom runs
//   stay 0-ULP bit-for-bit identical and D-092 row-invariant.
template <Nvfp4ScaleMode ScaleMode, int Cols, int Outs, int Warps, int Regions>
__global__ void __launch_bounds__(
    Warps * 32,
    (Cols == 4) ? (Warps == 8 ? 2 : 3)
                : ((Outs * Regions >= 4) ? (Warps == 8 ? 2 : 4) : (Warps == 8 ? 3 : 6)))
    Nvfp4Sm86VectorKernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(LLMP_PRECISION_E2M1_CVT)
  static_assert((Warps == 4 || Warps == 8) && (Outs == 1 || Outs == 2 || Outs == 4));
  static_assert(Regions == 1 || Regions == 2);
  constexpr bool kStagedAtoms = (ScaleMode == Nvfp4ScaleMode::kAtomsStaged);
  constexpr bool kCoopX = (Cols == 4);
  constexpr int kSpan = (Warps / 4) * Outs;
  extern __shared__ __align__(16) std::uint8_t smem_buf[];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t k_blocks = a.w.k / kNvfp4Block;
  const std::uint32_t pairs = k_blocks >> 1U;

  const std::uint64_t scale_region_bytes =
      kStagedAtoms
          ? (((static_cast<std::uint64_t>(4 * kSpan) * k_blocks) + 15U) & ~std::uint64_t{15U})
          : 0U;
  float4* const smem_x =
      kCoopX ? reinterpret_cast<float4*>(smem_buf + (static_cast<std::uint64_t>(Regions) *
                                                     scale_region_bytes))
             : nullptr;

  std::uint32_t n0 = 0U;
  std::uint32_t slot0 = 0U;
  if constexpr (kStagedAtoms) {
    constexpr std::uint32_t kBlocksPerAtom = 32U / static_cast<std::uint32_t>(kSpan);
    const std::uint32_t group = warp & 3U;
    const std::uint32_t sub = warp >> 2U;
    const std::uint32_t base_off = sub * static_cast<std::uint32_t>(Outs);
    n0 = ((blockIdx.x / kBlocksPerAtom) * kStagedRows) +
         ((blockIdx.x % kBlocksPerAtom) * static_cast<std::uint32_t>(kSpan)) + base_off +
         (32U * group);
    slot0 = base_off + (static_cast<std::uint32_t>(kSpan) * group);
  } else {
    n0 = ((blockIdx.x * static_cast<std::uint32_t>(Warps)) + warp) *
         static_cast<std::uint32_t>(Outs);
  }
  const bool active = kStagedAtoms ? true : (n0 < a.outputs);
  const bool cold = (static_cast<std::uint64_t>(a.outputs) * a.w.row_bytes *
                     static_cast<std::uint64_t>(Regions)) > kSm86ColdWeightBytes;

  const std::uint8_t* wdata[Regions][Outs];
  const std::uint8_t* wscale0[Regions] = {};
  float rscale[Regions][Outs];
#pragma unroll
  for (int reg = 0; reg < Regions; ++reg) {
    const Operand& op = (reg == 0) ? a.w : a.w2;
    const std::uint32_t first = (reg == 0) ? a.first : a.first2;
    if constexpr (kStagedAtoms) {
      wscale0[reg] = smem_buf + (static_cast<std::uint64_t>(reg) * scale_region_bytes) +
                     (static_cast<std::uint64_t>(slot0) * k_blocks);
    }
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint32_t r = first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
      wdata[reg][o] = op.data + (static_cast<std::uint64_t>(r) * op.row_bytes);
      rscale[reg][o] = RowScale(op, r);
    }
  }

  if constexpr (kStagedAtoms) {
    constexpr std::uint32_t kBlocksPerAtom = 32U / static_cast<std::uint32_t>(kSpan);
    const std::uint32_t atoms = a.w.k / (kNvfp4Block * kAtomBlocks);
    const std::uint32_t lines = atoms * static_cast<std::uint32_t>(kSpan);
#pragma unroll
    for (int reg = 0; reg < Regions; ++reg) {
      const Operand& op = (reg == 0) ? a.w : a.w2;
      const std::uint32_t first = (reg == 0) ? a.first : a.first2;
      const std::uint32_t base = first + ((blockIdx.x / kBlocksPerAtom) * kStagedRows) +
                                 ((blockIdx.x % kBlocksPerAtom) * static_cast<std::uint32_t>(kSpan));
      const std::uint8_t* const from =
          op.scales + (static_cast<std::uint64_t>(base / kStagedRows) * atoms * kAtomBytes) +
          ((base % 32U) * 16U);
      auto* const words = reinterpret_cast<std::uint32_t*>(
          smem_buf + (static_cast<std::uint64_t>(reg) * scale_region_bytes));
      for (std::uint32_t i = tid; i < lines; i += static_cast<std::uint32_t>(Warps * 32)) {
        const std::uint32_t atom = i / static_cast<std::uint32_t>(kSpan);
        const std::uint32_t b = i % static_cast<std::uint32_t>(kSpan);
        const auto* const sp = from + (static_cast<std::uint64_t>(atom) * kAtomBytes) + (b * 16U);
        const uint4 line = cold ? Sm86LoadStream128(sp) : __ldg(reinterpret_cast<const uint4*>(sp));
        words[(b * atoms) + atom] = line.x;
        words[((b + static_cast<std::uint32_t>(kSpan)) * atoms) + atom] = line.y;
        words[((b + (2U * static_cast<std::uint32_t>(kSpan))) * atoms) + atom] = line.z;
        words[((b + (3U * static_cast<std::uint32_t>(kSpan))) * atoms) + atom] = line.w;
      }
    }
    if constexpr (!kCoopX) {
      __syncthreads();
    }
  }

  if constexpr (!kCoopX) {
    if (!active) return;
  }

  const auto load_x_tile = [&](std::uint32_t tile_pair0) {
    if constexpr (kCoopX) {
      const std::uint32_t k0 = tile_pair0 * 32U;
      const std::uint32_t rem_vec4 =
          (a.w.k > k0) ? min(static_cast<std::uint32_t>(kCoopXTileVec4), (a.w.k - k0) >> 2U) : 0U;
      constexpr std::uint32_t kTotalVec4 = Cols * kCoopXTileVec4;
      constexpr std::uint32_t kThreads = Warps * 32U;
#pragma unroll
      for (std::uint32_t idx = tid; idx < kTotalVec4; idx += kThreads) {
        const std::uint32_t t = idx >> 8U;
        const std::uint32_t f4 = idx & 255U;
        if (t < a.rows && f4 < rem_vec4) {
          const auto* src = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + k0);
          smem_x[(t * kCoopXTileVec4) + SwizzleX4(f4)] = __ldg(src + f4);
        }
      }
    }
  };

  const auto fetch_codes = [&](std::uint32_t p, uint4 (&c)[Regions][Outs]) {
#pragma unroll
    for (int reg = 0; reg < Regions; ++reg) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const auto* const ptr = wdata[reg][o] + (static_cast<std::uint64_t>(p) * 16U);
        c[reg][o] = cold ? Sm86LoadStream128(ptr) : __ldg(reinterpret_cast<const uint4*>(ptr));
      }
    }
  };

  const auto fetch_scales = [&](std::uint32_t p, std::uint32_t (&sc16)[Regions][Outs]) {
#pragma unroll
    for (int reg = 0; reg < Regions; ++reg) {
      const Operand& op = (reg == 0) ? a.w : a.w2;
      const std::uint32_t first = (reg == 0) ? a.first : a.first2;
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        if constexpr (ScaleMode == Nvfp4ScaleMode::kAtomsStaged) {
          sc16[reg][o] = *reinterpret_cast<const std::uint16_t*>(
              wscale0[reg] + (static_cast<std::uint64_t>(o) * k_blocks) + (p * 2U));
        } else if constexpr (ScaleMode == Nvfp4ScaleMode::kAtomsUnstaged) {
          const std::uint32_t r = first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
          const std::uint8_t* sp = op.scales + AtomOffset(r, p * 2U, k_blocks);
          sc16[reg][o] = __ldg(reinterpret_cast<const std::uint16_t*>(sp));
        } else {
          const std::uint32_t r = first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
          const std::uint8_t* sp = op.scales + (static_cast<std::uint64_t>(r) * k_blocks) + (p * 2U);
          sc16[reg][o] = __ldg(reinterpret_cast<const std::uint16_t*>(sp));
        }
      }
    }
  };

  float acc[Regions][Outs][Cols];
#pragma unroll
  for (int reg = 0; reg < Regions; ++reg)
#pragma unroll
    for (int o = 0; o < Outs; ++o)
#pragma unroll
      for (int t = 0; t < Cols; ++t) acc[reg][o][t] = 0.0f;

  const auto consume_pair = [&](std::uint32_t p, std::uint32_t local_p,
                                const uint4 (&c)[Regions][Outs],
                                const std::uint32_t (&sc16)[Regions][Outs]) {
    float2 sc_pair[Regions][Outs];
#pragma unroll
    for (int reg = 0; reg < Regions; ++reg) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        sc_pair[reg][o] = Ue4m3x2Scaled14(sc16[reg][o]);
      }
    }
#pragma unroll
    for (int seg_half = 0; seg_half < 2; ++seg_half) {
#pragma unroll
      for (int w_idx = 0; w_idx < 2; ++w_idx) {
        const std::uint32_t q_off = static_cast<std::uint32_t>((seg_half * 4) + (w_idx * 2));
        float4 xa[Cols];
        float4 xb[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (Cols == 1 || static_cast<std::uint32_t>(t) < a.rows) {
            if constexpr (kCoopX) {
              const std::uint32_t base_f4 = (local_p * 8U) + q_off;
              const std::uint32_t row_off = static_cast<std::uint32_t>(t) * kCoopXTileVec4;
              xa[t] = smem_x[row_off + SwizzleX4(base_f4)];
              xb[t] = smem_x[row_off + SwizzleX4(base_f4 + 1U)];
            } else {
              const auto* xp = reinterpret_cast<const float4*>(
                  a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (p * 32U)) +
                  q_off;
              xa[t] = __ldg(xp);
              xb[t] = __ldg(xp + 1);
            }
          }
        }
#pragma unroll
        for (int reg = 0; reg < Regions; ++reg) {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint32_t word = (seg_half == 0) ? (w_idx == 0 ? c[reg][o].x : c[reg][o].y)
                                                       : (w_idx == 0 ? c[reg][o].z : c[reg][o].w);
            const float sc = (seg_half == 0) ? sc_pair[reg][o].x : sc_pair[reg][o].y;
            const float ts = rscale[reg][o];
            float w8[8];
            UnpackE2m1Word8(word, w8);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              w8[i] = __fmul_rn(__fmul_rn(w8[i], sc), ts);
            }
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (Cols == 1 || static_cast<std::uint32_t>(t) < a.rows) {
                float s = acc[reg][o][t];
                s = fmaf(w8[0], xa[t].x, s);
                s = fmaf(w8[1], xa[t].y, s);
                s = fmaf(w8[2], xa[t].z, s);
                s = fmaf(w8[3], xa[t].w, s);
                s = fmaf(w8[4], xb[t].x, s);
                s = fmaf(w8[5], xb[t].y, s);
                s = fmaf(w8[6], xb[t].z, s);
                s = fmaf(w8[7], xb[t].w, s);
                acc[reg][o][t] = s;
              }
            }
          }
        }
      }
    }
  };

  if constexpr (kCoopX) {
    uint4 cur_c[Regions][Outs];
    if (active && lane < pairs) {
      fetch_codes(lane, cur_c);
    }
    for (std::uint32_t tile_p0 = 0U; tile_p0 < pairs; tile_p0 += 32U) {
      if (tile_p0 > 0U) __syncthreads();
      load_x_tile(tile_p0);
      __syncthreads();
      const std::uint32_t p = tile_p0 + lane;
      if (active && p < pairs) {
        std::uint32_t cur_sc[Regions][Outs];
        fetch_scales(p, cur_sc);
        uint4 nxt_c[Regions][Outs];
        const std::uint32_t p_nxt = p + 32U;
        if (p_nxt < pairs) {
          fetch_codes(p_nxt, nxt_c);
        }
        consume_pair(p, lane, cur_c, cur_sc);
        if (p_nxt < pairs) {
#pragma unroll
          for (int reg = 0; reg < Regions; ++reg) {
#pragma unroll
            for (int o = 0; o < Outs; ++o) cur_c[reg][o] = nxt_c[reg][o];
          }
        }
      }
    }
    if (!active) return;
  } else if (lane < pairs) {
    uint4 cur_c[Regions][Outs];
    std::uint32_t cur_sc[Regions][Outs];
    fetch_codes(lane, cur_c);
    fetch_scales(lane, cur_sc);
    for (std::uint32_t p = lane; p < pairs; p += 32U) {
      uint4 nxt_c[Regions][Outs];
      std::uint32_t nxt_sc[Regions][Outs];
      const std::uint32_t p_nxt = p + 32U;
      if (p_nxt < pairs) {
        fetch_codes(p_nxt, nxt_c);
        fetch_scales(p_nxt, nxt_sc);
      }
      consume_pair(p, 0U, cur_c, cur_sc);
      if (p_nxt < pairs) {
#pragma unroll
        for (int reg = 0; reg < Regions; ++reg) {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            cur_c[reg][o] = nxt_c[reg][o];
            cur_sc[reg][o] = nxt_sc[reg][o];
          }
        }
      }
    }
  }

#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    if (n >= a.outputs) continue;
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s0 = WarpSum(acc[0][o][t]);
        if constexpr (Regions == 2) {
          const float s1 = WarpSum(acc[1][o][t]);
          if (lane == 0U) {
            a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = Sm86Glu(a.glu, s0, s1, a.limit);
          }
        } else {
          if (lane == 0U) {
            float out = s0;
            if (a.c != nullptr) {
              out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n]);
            }
            if (a.relu2) {
              out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
            }
            a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = out;
          }
        }
      }
    }
  }
#else
  (void)a;
#endif
}

template <Nvfp4ScaleMode ScaleMode, int Cols, int Outs, int Warps, int Regions>
Status LaunchNvfp4Sm86Inst(const Args& a, cudaStream_t s) {
  constexpr bool kStagedAtoms = (ScaleMode == Nvfp4ScaleMode::kAtomsStaged);
  constexpr int kSpan = (Warps / 4) * Outs;
  const std::uint64_t scale_region =
      kStagedAtoms ? (((static_cast<std::uint64_t>(4 * kSpan) * (a.w.k / kNvfp4Block)) + 15U) &
                      ~std::uint64_t{15U})
                   : 0U;
  const std::size_t smem = static_cast<std::size_t>(
      (scale_region * static_cast<std::uint64_t>(Regions)) + (Cols == 4 ? kCoopXBytes : 0U));
  const dim3 grid(kStagedAtoms
                      ? ((a.outputs / kStagedRows) * (32U / static_cast<std::uint32_t>(kSpan)))
                      : Blocks(a.outputs, static_cast<std::uint32_t>(Warps * Outs)));
  Nvfp4Sm86VectorKernel<ScaleMode, Cols, Outs, Warps, Regions><<<grid, Warps * 32, smem, s>>>(a);
  return Launched(Regions == 2 ? "llmp.decode.vector_glu"
                               : (Outs == 1 ? "llmp.decode.vector" : "llmp.decode.vector_outs"));
}

// Pre-Blackwell (sm_80..89) register-direct m16n8k16 small-M (M = 2..8) NVFP4
// decode kernel for both plain products (Regions=1) and fused Gate+Up GLU
// (Regions=2), split and scale-atom layouts. Reads 4-bit weights ONCE across
// M=2..8 activation rows with ld.global.cs streaming. Optimistically prescales
// per K-tile by 2^10 (maps {0} U [2^-24, 32] -> [2^-14, 32768] normal FP16)
// and isolates <= 64 finite outliers (including > 32 and intra-MMA tiny values
// < max16 * 2^-16) in 53-bit binary64 from warp-resident registers (Sm86AccumTileExcept). Tiles with <= 16 prescaled exceptions stay
// in prescaled immediately with zero unscaled scan. When prescaled exceptions
// exceed 16, a deferred L1-hot unscaled count tallies mandatory exceptions
// (!Sm86ElemSafeUnscaled) and non-exact (32, 8192] FP16 residuals; the tile
// switches to unscaled 1.0x FP16 when unscaled needs fewer exceptions (or
// prescaled overflows 64 and unscaled <= 64). Promotes overflow (> 64
// exceptions in both modes), huge/tiny/non-finite activations (|x| > 2^18,
// 0 < |x| < 2^-45, or Inf/NaN), or extreme tensor scales outside
// {0} U [2^-24, 2^10] to out-of-line whole-K 106-bit double-double
// (Sm86FallbackWholeRowDD); repairs individual outputs hitting F32
// cancellation (|final| < peak * 2^-14) on unscaled, exception, or high-peak
// (|acc| > 256) prescaled tiles cooperatively across all 128 threads in
// out-of-line 106-bit double-double (Sm86RepairOutputsDD).
template <bool kAtoms, int Regions, int kWarpsN, int kWarpsK>
__global__ void __launch_bounds__(128, 4)
    Nvfp4Sm86SmallMMmaKernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(LLMP_PRECISION_E2M1_CVT)
  static_assert(kWarpsN * kWarpsK == 4);
  static_assert(Regions == 1 || Regions == 2);
  constexpr std::uint32_t kThreads = 128U;
  constexpr std::uint32_t kTileOut = static_cast<std::uint32_t>(kWarpsN) * 16U;
  constexpr std::uint32_t kKIter = static_cast<std::uint32_t>(kWarpsK) * 128U;
  constexpr std::uint32_t kXStride = (kKIter / 2U) + 2U;
  constexpr int kMaxExcept = 64;
  constexpr int kPreferPrescaled = 16;
  constexpr float kCancelRelThresh = 0x1.0p-14f;
  __shared__ alignas(16) std::uint32_t x_smem[2][8][kXStride];
  __shared__ float peak_smem[128][Regions * 4];
  __shared__ int except_count[4];
  __shared__ int unscaled_except_count[4];
  __shared__ std::uint16_t except_mk[2][kMaxExcept];
  __shared__ float except_x[2][kMaxExcept];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t wn = warp % static_cast<std::uint32_t>(kWarpsN);
  const std::uint32_t wk = warp / static_cast<std::uint32_t>(kWarpsN);
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t g = lane >> 2U;  // 0..7
  const std::uint32_t q = lane & 3U;   // 0..3
  const std::uint32_t q4 = q << 2U;

  const std::uint32_t n0 = (blockIdx.x * kTileOut) + (wn * 16U);
  const std::uint32_t max_o = a.outputs - 1U;
  const std::uint32_t k_blocks = a.w.k / kNvfp4Block;
  const std::uint32_t total_iters = a.w.k / kKIter;
  const bool cold = (static_cast<std::uint64_t>(a.outputs) * a.w.row_bytes *
                     static_cast<std::uint64_t>(Regions)) > kSm86ColdWeightBytes;

  const std::uint32_t blk0 = (wk * 8U) + (q << 1U);
  const std::uint64_t w_off0 =
      (static_cast<std::uint64_t>(wk) * 64U) + (static_cast<std::uint64_t>(q) << 4U);
  constexpr std::uint64_t kWIterStride = static_cast<std::uint64_t>(kKIter) >> 1U;
  constexpr std::uint64_t kScIterStride =
      kAtoms ? (static_cast<std::uint64_t>(kWarpsK) * 2U * kAtomBytes)
             : (static_cast<std::uint64_t>(kWarpsK) * 8U);

  const std::uint8_t* w0_base[Regions];
  const std::uint8_t* w1_base[Regions];
  const std::uint8_t* sc0_base[Regions];
  const std::uint8_t* sc1_base[Regions];
  float ts0[Regions];
  float ts1[Regions];
#pragma unroll
  for (int reg = 0; reg < Regions; ++reg) {
    const Operand& op = (reg == 0) ? a.w : a.w2;
    const std::uint32_t first = (reg == 0) ? a.first : a.first2;
    const std::uint32_t r0 = first + min(n0 + g, max_o);
    const std::uint32_t r1 = first + min(n0 + g + 8U, max_o);
    w0_base[reg] = op.data + (static_cast<std::uint64_t>(r0) * op.row_bytes) + w_off0;
    w1_base[reg] = op.data + (static_cast<std::uint64_t>(r1) * op.row_bytes) + w_off0;
    ts0[reg] = RowScale(op, r0);
    ts1[reg] = RowScale(op, r1);
    if constexpr (kAtoms) {
      sc0_base[reg] = op.scales + AtomOffset(r0, blk0, k_blocks);
      sc1_base[reg] = op.scales + AtomOffset(r1, blk0, k_blocks);
    } else {
      sc0_base[reg] = op.scales + (static_cast<std::uint64_t>(r0) * k_blocks) + blk0;
      sc1_base[reg] = op.scales + (static_cast<std::uint64_t>(r1) * k_blocks) + blk0;
    }
  }

  bool ts_safe_lane = true;
#pragma unroll
  for (int reg = 0; reg < Regions; ++reg) {
    ts_safe_lane =
        ts_safe_lane && Sm86IsNormalFastScale(ts0[reg]) && Sm86IsNormalFastScale(ts1[reg]);
  }
  const std::uint32_t m0 = q * 2U;
  const std::uint32_t m1 = m0 + 1U;

  // Optimistic prescaled loader: prescales {0} U [2^-24, 32] by 2^10 into
  // strictly normal FP16 ([2^-14, 32768]) in (q, q+4) order. All finite
  // outliers outside {0} U [2^-24, 32] (including (32, 2^18]) are isolated in
  // except_mk/except_x. Ordinary tiles (n_pre <= kPreferPrescaled) pay zero
  // unscaled-exception counting overhead.
  const auto load_x_f16_prescaled = [&](int stage, std::uint32_t cnt_slot,
                                        std::uint32_t k0) -> bool {
    constexpr std::uint32_t kGroups8 = kKIter / 8U;
    static_assert((kGroups8 & 15U) == 0U);
    const std::uint32_t total = a.rows * kGroups8;
    bool local_whole_f64 = false;
    for (std::uint32_t idx = tid; idx < total; idx += kThreads) {
      const std::uint32_t m = idx / kGroups8;
      const std::uint32_t g8 = idx - (m * kGroups8);
      const float* const xp =
          a.x + (static_cast<std::uint64_t>(m) * a.x_stride) + k0 + (g8 * 8U);
      float4 va = __ldg(reinterpret_cast<const float4*>(xp));
      float4 vb = __ldg(reinterpret_cast<const float4*>(xp + 4U));
      bool has_tiny = false;
      if (!(Sm86ElemSafeUnscaledSmall(va.x) && Sm86ElemSafeUnscaledSmall(va.y) &&
            Sm86ElemSafeUnscaledSmall(va.z) && Sm86ElemSafeUnscaledSmall(va.w) &&
            Sm86ElemSafeUnscaledSmall(vb.x) && Sm86ElemSafeUnscaledSmall(vb.y) &&
            Sm86ElemSafeUnscaledSmall(vb.z) && Sm86ElemSafeUnscaledSmall(vb.w))) {
        const std::uint32_t k_in_tile = g8 * 8U;
        const auto handle_elem = [&](float& v, std::uint32_t dk) {
          if (!Sm86ElemSafePrescaled(v)) {
            if (Sm86ElemWholeF64(v)) {
              local_whole_f64 = true;
            } else {
              const int slot = atomicAdd(&except_count[cnt_slot], 1);
              if (slot < kMaxExcept) {
                except_mk[stage][slot] =
                    static_cast<std::uint16_t>((m << 10U) | (k_in_tile + dk));
                except_x[stage][slot] = v;
              }
            }
            v = 0.0f;
          } else if (!Sm86ElemSafeUnscaledSmall(v)) {
            has_tiny = true;
          }
        };
        handle_elem(va.x, 0U);
        handle_elem(va.y, 1U);
        handle_elem(va.z, 2U);
        handle_elem(va.w, 3U);
        handle_elem(vb.x, 4U);
        handle_elem(vb.y, 5U);
        handle_elem(vb.z, 6U);
        handle_elem(vb.w, 7U);
      }
      // Deterministic warp-uniform mask (total is a multiple of 16, so every
      // active warp has either 32 or 16 active lanes) avoids ITS __activemask()
      // UB and lane-varying pair_mask sync overhead.
      const std::uint32_t active_mask =
          ((idx - lane) + 32U <= total) ? 0xFFFFFFFFU : 0x0000FFFFU;
      if (__any_sync(active_mask, has_tiny ? 1 : 0)) {
        const float max8 = fmaxf(fmaxf(fmaxf(fabsf(va.x), fabsf(va.y)),
                                       fmaxf(fabsf(va.z), fabsf(va.w))),
                                 fmaxf(fmaxf(fabsf(vb.x), fabsf(vb.y)),
                                       fmaxf(fabsf(vb.z), fabsf(vb.w))));
        const float max16 = fmaxf(max8, __shfl_xor_sync(active_mask, max8, 1));
        if (has_tiny) {
          const float thresh = max16 * 0x1.0p-16f;
          const std::uint32_t k_in_tile = g8 * 8U;
          const auto isolate_tiny = [&](float& v, std::uint32_t dk) {
            if (v != 0.0f && fabsf(v) < thresh) {
              const int slot = atomicAdd(&except_count[cnt_slot], 1);
              if (slot < kMaxExcept) {
                except_mk[stage][slot] =
                    static_cast<std::uint16_t>((m << 10U) | (k_in_tile + dk));
                except_x[stage][slot] = v;
              }
              v = 0.0f;
            }
          };
          isolate_tiny(va.x, 0U);
          isolate_tiny(va.y, 1U);
          isolate_tiny(va.z, 2U);
          isolate_tiny(va.w, 3U);
          isolate_tiny(vb.x, 4U);
          isolate_tiny(vb.y, 5U);
          isolate_tiny(vb.z, 6U);
          isolate_tiny(vb.w, 7U);
        }
      }
      std::uint32_t* const dst = &x_smem[stage][m][g8 * 4U];
      dst[0] = Sm86PackF16x2(va.x * kSm86XPrescale, vb.x * kSm86XPrescale);
      dst[1] = Sm86PackF16x2(va.y * kSm86XPrescale, vb.y * kSm86XPrescale);
      dst[2] = Sm86PackF16x2(va.z * kSm86XPrescale, vb.z * kSm86XPrescale);
      dst[3] = Sm86PackF16x2(va.w * kSm86XPrescale, vb.w * kSm86XPrescale);
    }
    return local_whole_f64;
  };

  // Deferred L1-hot count of total unscaled exceptions (both mandatory
  // !Sm86ElemSafeUnscaled elements AND non-exact (32, 8192] FP16 residuals).
  // Runs only when prescaled exceptions exceed kPreferPrescaled.
  const auto count_x_unscaled_exc = [&](std::uint32_t cnt_slot, std::uint32_t k0) {
    constexpr std::uint32_t kGroups8 = kKIter / 8U;
    const std::uint32_t total = a.rows * kGroups8;
    int local_unscaled_exc = 0;
    for (std::uint32_t idx = tid; idx < total; idx += kThreads) {
      const std::uint32_t m = idx / kGroups8;
      const std::uint32_t g8 = idx - (m * kGroups8);
      const float* const xp =
          a.x + (static_cast<std::uint64_t>(m) * a.x_stride) + k0 + (g8 * 8U);
      const float4 va = __ldg(reinterpret_cast<const float4*>(xp));
      const float4 vb = __ldg(reinterpret_cast<const float4*>(xp + 4U));
      if (!(Sm86ElemSafeUnscaledSmall(va.x) && Sm86ElemSafeUnscaledSmall(va.y) &&
            Sm86ElemSafeUnscaledSmall(va.z) && Sm86ElemSafeUnscaledSmall(va.w) &&
            Sm86ElemSafeUnscaledSmall(vb.x) && Sm86ElemSafeUnscaledSmall(vb.y) &&
            Sm86ElemSafeUnscaledSmall(vb.z) && Sm86ElemSafeUnscaledSmall(vb.w))) {
        const auto is_unscaled_exc = [](float v) -> int {
          if (!Sm86ElemSafeUnscaled(v)) return 1;
          if (Sm86ElemSafeUnscaledSmall(v)) return 0;
          return (v != __half2float(__float2half(v))) ? 1 : 0;
        };
        local_unscaled_exc += is_unscaled_exc(va.x) + is_unscaled_exc(va.y) +
                              is_unscaled_exc(va.z) + is_unscaled_exc(va.w) +
                              is_unscaled_exc(vb.x) + is_unscaled_exc(vb.y) +
                              is_unscaled_exc(vb.z) + is_unscaled_exc(vb.w);
      }
    }
    if (__any_sync(0xFFFFFFFFU, local_unscaled_exc != 0)) {
      int sum = local_unscaled_exc;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, off);
      }
      if (lane == 0U) {
        atomicAdd(&unscaled_except_count[cnt_slot], sum);
      }
    }
  };

  // Unscaled 1.0x re-pack (L1-hot) when unscaled has <= kMaxExcept total
  // exceptions (mandatory !Sm86ElemSafeUnscaled + non-exact (32, 8192]
  // residuals) and either prescaled overflowed or unscaled has fewer exceptions
  // than prescaled. Every mandatory exception and non-exact residual is
  // guaranteed to fit in [0, n_uns) <= kMaxExcept without dropping any term.
  const auto load_x_f16_unscaled = [&](int stage, std::uint32_t cnt_slot, std::uint32_t k0) {
    constexpr std::uint32_t kGroups8 = kKIter / 8U;
    const std::uint32_t total = a.rows * kGroups8;
    for (std::uint32_t idx = tid; idx < total; idx += kThreads) {
      const std::uint32_t m = idx / kGroups8;
      const std::uint32_t g8 = idx - (m * kGroups8);
      const float* const xp =
          a.x + (static_cast<std::uint64_t>(m) * a.x_stride) + k0 + (g8 * 8U);
      float4 va = __ldg(reinterpret_cast<const float4*>(xp));
      float4 vb = __ldg(reinterpret_cast<const float4*>(xp + 4U));
      if (!(Sm86ElemSafeUnscaledSmall(va.x) && Sm86ElemSafeUnscaledSmall(va.y) &&
            Sm86ElemSafeUnscaledSmall(va.z) && Sm86ElemSafeUnscaledSmall(va.w) &&
            Sm86ElemSafeUnscaledSmall(vb.x) && Sm86ElemSafeUnscaledSmall(vb.y) &&
            Sm86ElemSafeUnscaledSmall(vb.z) && Sm86ElemSafeUnscaledSmall(vb.w))) {
        const std::uint32_t k_in_tile = g8 * 8U;
        const auto handle_unscaled = [&](float& v, std::uint32_t dk) {
          if (!Sm86ElemSafeUnscaled(v)) {
            const int slot = atomicAdd(&except_count[cnt_slot], 1);
            if (slot < kMaxExcept) {
              except_mk[stage][slot] =
                  static_cast<std::uint16_t>((m << 10U) | (k_in_tile + dk));
              except_x[stage][slot] = v;
            }
            v = 0.0f;
          } else if (!Sm86ElemSafeUnscaledSmall(v)) {
            const float h = __half2float(__float2half(v));
            const float err = v - h;
            if (err != 0.0f) {
              const int slot = atomicAdd(&except_count[cnt_slot], 1);
              if (slot < kMaxExcept) {
                except_mk[stage][slot] =
                    static_cast<std::uint16_t>((m << 10U) | (k_in_tile + dk));
                except_x[stage][slot] = err;
              }
              v = h;
            }
          }
        };
        handle_unscaled(va.x, 0U);
        handle_unscaled(va.y, 1U);
        handle_unscaled(va.z, 2U);
        handle_unscaled(va.w, 3U);
        handle_unscaled(vb.x, 4U);
        handle_unscaled(vb.y, 5U);
        handle_unscaled(vb.z, 6U);
        handle_unscaled(vb.w, 7U);
      }
      std::uint32_t* const dst = &x_smem[stage][m][g8 * 4U];
      dst[0] = Sm86PackF16x2(va.x, vb.x);
      dst[1] = Sm86PackF16x2(va.y, vb.y);
      dst[2] = Sm86PackF16x2(va.z, vb.z);
      dst[3] = Sm86PackF16x2(va.w, vb.w);
    }
  };

  const auto finalize_x_tile = [&](int stage, std::uint32_t cnt_slot, std::uint32_t k0,
                                   bool local_whole_f64, float& out_scale_inv,
                                   int& out_n_exc) -> bool {
    if (__syncthreads_or(local_whole_f64 ? 1 : 0) != 0) {
      return true;
    }
    const int n_pre = except_count[cnt_slot];
    if (n_pre <= kPreferPrescaled) {
      out_scale_inv = kSm86XPrescaleInv;
      out_n_exc = n_pre;
      return false;
    }
    count_x_unscaled_exc(cnt_slot, k0);
    __syncthreads();
    const int n_uns = unscaled_except_count[cnt_slot];
    if (n_pre <= kMaxExcept && n_uns >= n_pre) {
      out_scale_inv = kSm86XPrescaleInv;
      out_n_exc = n_pre;
      return false;
    }
    if (n_uns > kMaxExcept) {
      return true;
    }
    // All threads finished reading except_count[cnt_slot] before the
    // __syncthreads() above, so resetting it here is WAR-race-free.
    if (tid == 0U) {
      except_count[cnt_slot] = 0;
    }
    __syncthreads();
    load_x_f16_unscaled(stage, cnt_slot, k0);
    __syncthreads();
    out_scale_inv = 1.0f;
    out_n_exc = n_uns;
    return false;
  };

  const auto load_w = [&](std::uint32_t iter_idx, uint4 (&w0)[Regions], uint4 (&w1)[Regions],
                          float2 (&s0)[Regions], float2 (&s1)[Regions]) {
    const std::uint64_t w_off = static_cast<std::uint64_t>(iter_idx) * kWIterStride;
    const std::uint64_t sc_off = static_cast<std::uint64_t>(iter_idx) * kScIterStride;
#pragma unroll
    for (int reg = 0; reg < Regions; ++reg) {
      w0[reg] = cold ? Sm86LoadStream128(w0_base[reg] + w_off)
                     : __ldg(reinterpret_cast<const uint4*>(w0_base[reg] + w_off));
      w1[reg] = cold ? Sm86LoadStream128(w1_base[reg] + w_off)
                     : __ldg(reinterpret_cast<const uint4*>(w1_base[reg] + w_off));
      const std::uint32_t sc0_16 =
          __ldg(reinterpret_cast<const std::uint16_t*>(sc0_base[reg] + sc_off));
      const std::uint32_t sc1_16 =
          __ldg(reinterpret_cast<const std::uint16_t*>(sc1_base[reg] + sc_off));
      s0[reg] = Ue4m3x2Scaled14(sc0_16);
      s1[reg] = Ue4m3x2Scaled14(sc1_16);
    }
  };

  float acc[Regions][4];
#pragma unroll
  for (int reg = 0; reg < Regions; ++reg) {
    acc[reg][0] = 0.0f;
    acc[reg][1] = 0.0f;
    acc[reg][2] = 0.0f;
    acc[reg][3] = 0.0f;
    peak_smem[tid][(reg * 4) + 0] = 0.0f;
    peak_smem[tid][(reg * 4) + 1] = 0.0f;
    peak_smem[tid][(reg * 4) + 2] = 0.0f;
    peak_smem[tid][(reg * 4) + 3] = 0.0f;
  }

  uint4 w0_cur[Regions];
  uint4 w1_cur[Regions];
  float2 s0_cur[Regions];
  float2 s1_cur[Regions];

  if (tid < 4U) {
    except_count[tid] = 0;
    unscaled_except_count[tid] = 0;
  }
  float cur_scale_inv = kSm86XPrescaleInv;
  int cur_n_exc = 0;
  bool used_unscaled = false;
  bool local_track_peak = false;
  bool use_f64 = (__syncthreads_and(ts_safe_lane ? 1 : 0) == 0);
  if (!use_f64 && total_iters > 0U) {
    load_w(0U, w0_cur, w1_cur, s0_cur, s1_cur);
    const bool whole0 = load_x_f16_prescaled(0, 0U, 0U);
    if (finalize_x_tile(0, 0U, 0U, whole0, cur_scale_inv, cur_n_exc)) {
      use_f64 = true;
    } else if (cur_scale_inv == 1.0f) {
      used_unscaled = true;
      local_track_peak = true;
    }
  }

  const std::uint32_t x_warp_base = wk * 64U;
  if (!use_f64) {
    for (std::uint32_t iter = 0U; iter < total_iters; ++iter) {
      const int cur = static_cast<int>(iter & 1U);
      const int nxt = cur ^ 1;
      const std::uint32_t nxt_cnt = (iter + 1U) & 3U;
      const std::uint32_t clr_cnt = (iter + 2U) & 3U;
      if (tid == 0U) {
        except_count[clr_cnt] = 0;
        unscaled_except_count[clr_cnt] = 0;
      }
      uint4 w0_nxt[Regions];
      uint4 w1_nxt[Regions];
      float2 s0_nxt[Regions];
      float2 s1_nxt[Regions];
      bool next_whole_f64 = false;
      if (iter + 1U < total_iters) {
        load_w(iter + 1U, w0_nxt, w1_nxt, s0_nxt, s1_nxt);
        next_whole_f64 = load_x_f16_prescaled(nxt, nxt_cnt, (iter + 1U) * kKIter);
      }

      float ts0_tile[Regions];
      float ts1_tile[Regions];
#pragma unroll
      for (int reg = 0; reg < Regions; ++reg) {
        ts0_tile[reg] = ts0[reg] * cur_scale_inv;
        ts1_tile[reg] = ts1[reg] * cur_scale_inv;
      }

      const int n_exc = cur_n_exc;
      if (!used_unscaled) {
        float tile_peak = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          {
            const std::uint32_t xoff = x_warp_base + (static_cast<std::uint32_t>(h) * 16U) + q;
            const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
            const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
#pragma unroll
            for (int reg = 0; reg < Regions; ++reg) {
              const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur[reg].x, h, 4);
              const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur[reg].y, h, 4);
              const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur[reg].x, h, 4);
              const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur[reg].y, h, 4);
              const float sc0 = __shfl_sync(0xFFFFFFFFU, s0_cur[reg].x, h, 4);
              const float sc1 = __shfl_sync(0xFFFFFFFFU, s1_cur[reg].x, h, 4);
              const std::uint32_t af[4] = {UnpackE2m1PairF16(u0, q4), UnpackE2m1PairF16(v0, q4),
                                           UnpackE2m1PairF16(u1, q4), UnpackE2m1PairF16(v1, q4)};
              float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              Sm86MmaF16F32(part, af, xb0, xb1);
              const float s0_eff = sc0 * ts0_tile[reg];
              const float s1_eff = sc1 * ts1_tile[reg];
              acc[reg][0] = fmaf(part[0], s0_eff, acc[reg][0]);
              acc[reg][1] = fmaf(part[1], s0_eff, acc[reg][1]);
              acc[reg][2] = fmaf(part[2], s1_eff, acc[reg][2]);
              acc[reg][3] = fmaf(part[3], s1_eff, acc[reg][3]);
              tile_peak = fmaxf(tile_peak,
                                fmaxf(fmaxf(fabsf(acc[reg][0]), fabsf(acc[reg][1])),
                                      fmaxf(fabsf(acc[reg][2]), fabsf(acc[reg][3]))));
            }
          }
          {
            const std::uint32_t xoff = x_warp_base + (static_cast<std::uint32_t>(h) * 16U) + 8U + q;
            const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
            const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
#pragma unroll
            for (int reg = 0; reg < Regions; ++reg) {
              const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur[reg].z, h, 4);
              const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur[reg].w, h, 4);
              const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur[reg].z, h, 4);
              const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur[reg].w, h, 4);
              const float sc0 = __shfl_sync(0xFFFFFFFFU, s0_cur[reg].y, h, 4);
              const float sc1 = __shfl_sync(0xFFFFFFFFU, s1_cur[reg].y, h, 4);
              const std::uint32_t af[4] = {UnpackE2m1PairF16(u0, q4), UnpackE2m1PairF16(v0, q4),
                                           UnpackE2m1PairF16(u1, q4), UnpackE2m1PairF16(v1, q4)};
              float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              Sm86MmaF16F32(part, af, xb0, xb1);
              const float s0_eff = sc0 * ts0_tile[reg];
              const float s1_eff = sc1 * ts1_tile[reg];
              acc[reg][0] = fmaf(part[0], s0_eff, acc[reg][0]);
              acc[reg][1] = fmaf(part[1], s0_eff, acc[reg][1]);
              acc[reg][2] = fmaf(part[2], s1_eff, acc[reg][2]);
              acc[reg][3] = fmaf(part[3], s1_eff, acc[reg][3]);
              tile_peak = fmaxf(tile_peak,
                                fmaxf(fmaxf(fabsf(acc[reg][0]), fabsf(acc[reg][1])),
                                      fmaxf(fabsf(acc[reg][2]), fabsf(acc[reg][3]))));
            }
          }
        }
        // Record peak_smem once per K-tile only when intra-tile |acc| exceeded
        // 256.0f so both intra-tile and cross-tile high-peak cancellations are
        // caught with zero peak_smem writes on ordinary workloads.
        if (tile_peak > 256.0f) {
          local_track_peak = true;
#pragma unroll
          for (int reg = 0; reg < Regions; ++reg) {
            const int base = reg * 4;
            peak_smem[tid][base + 0] = fmaxf(peak_smem[tid][base + 0], tile_peak);
            peak_smem[tid][base + 1] = fmaxf(peak_smem[tid][base + 1], tile_peak);
            peak_smem[tid][base + 2] = fmaxf(peak_smem[tid][base + 2], tile_peak);
            peak_smem[tid][base + 3] = fmaxf(peak_smem[tid][base + 3], tile_peak);
          }
        }
      } else {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          {
            const std::uint32_t xoff = x_warp_base + (static_cast<std::uint32_t>(h) * 16U) + q;
            const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
            const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
#pragma unroll
            for (int reg = 0; reg < Regions; ++reg) {
              const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur[reg].x, h, 4);
              const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur[reg].y, h, 4);
              const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur[reg].x, h, 4);
              const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur[reg].y, h, 4);
              const float sc0 = __shfl_sync(0xFFFFFFFFU, s0_cur[reg].x, h, 4);
              const float sc1 = __shfl_sync(0xFFFFFFFFU, s1_cur[reg].x, h, 4);
              const std::uint32_t af[4] = {UnpackE2m1PairF16(u0, q4), UnpackE2m1PairF16(v0, q4),
                                           UnpackE2m1PairF16(u1, q4), UnpackE2m1PairF16(v1, q4)};
              float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              Sm86MmaF16F32(part, af, xb0, xb1);
              const float s0_eff = sc0 * ts0_tile[reg];
              const float s1_eff = sc1 * ts1_tile[reg];
              acc[reg][0] = fmaf(part[0], s0_eff, acc[reg][0]);
              acc[reg][1] = fmaf(part[1], s0_eff, acc[reg][1]);
              acc[reg][2] = fmaf(part[2], s1_eff, acc[reg][2]);
              acc[reg][3] = fmaf(part[3], s1_eff, acc[reg][3]);
              const int base = reg * 4;
              peak_smem[tid][base + 0] = fmaxf(peak_smem[tid][base + 0], fabsf(acc[reg][0]));
              peak_smem[tid][base + 1] = fmaxf(peak_smem[tid][base + 1], fabsf(acc[reg][1]));
              peak_smem[tid][base + 2] = fmaxf(peak_smem[tid][base + 2], fabsf(acc[reg][2]));
              peak_smem[tid][base + 3] = fmaxf(peak_smem[tid][base + 3], fabsf(acc[reg][3]));
            }
          }
          {
            const std::uint32_t xoff = x_warp_base + (static_cast<std::uint32_t>(h) * 16U) + 8U + q;
            const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
            const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
#pragma unroll
            for (int reg = 0; reg < Regions; ++reg) {
              const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur[reg].z, h, 4);
              const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur[reg].w, h, 4);
              const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur[reg].z, h, 4);
              const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur[reg].w, h, 4);
              const float sc0 = __shfl_sync(0xFFFFFFFFU, s0_cur[reg].y, h, 4);
              const float sc1 = __shfl_sync(0xFFFFFFFFU, s1_cur[reg].y, h, 4);
              const std::uint32_t af[4] = {UnpackE2m1PairF16(u0, q4), UnpackE2m1PairF16(v0, q4),
                                           UnpackE2m1PairF16(u1, q4), UnpackE2m1PairF16(v1, q4)};
              float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              Sm86MmaF16F32(part, af, xb0, xb1);
              const float s0_eff = sc0 * ts0_tile[reg];
              const float s1_eff = sc1 * ts1_tile[reg];
              acc[reg][0] = fmaf(part[0], s0_eff, acc[reg][0]);
              acc[reg][1] = fmaf(part[1], s0_eff, acc[reg][1]);
              acc[reg][2] = fmaf(part[2], s1_eff, acc[reg][2]);
              acc[reg][3] = fmaf(part[3], s1_eff, acc[reg][3]);
              const int base = reg * 4;
              peak_smem[tid][base + 0] = fmaxf(peak_smem[tid][base + 0], fabsf(acc[reg][0]));
              peak_smem[tid][base + 1] = fmaxf(peak_smem[tid][base + 1], fabsf(acc[reg][1]));
              peak_smem[tid][base + 2] = fmaxf(peak_smem[tid][base + 2], fabsf(acc[reg][2]));
              peak_smem[tid][base + 3] = fmaxf(peak_smem[tid][base + 3], fabsf(acc[reg][3]));
            }
          }
        }
      }
      if (n_exc > 0) {
        Sm86AccumTileExcept<Regions, kWarpsK>(
            q, wk, n_exc, except_mk[cur], except_x[cur], w0_cur, w1_cur, s0_cur, s1_cur, ts0, ts1,
            acc, peak_smem[tid], local_track_peak);
      }

      if (iter + 1U < total_iters) {
        if (finalize_x_tile(nxt, nxt_cnt, (iter + 1U) * kKIter, next_whole_f64, cur_scale_inv,
                            cur_n_exc)) {
          use_f64 = true;
          break;
        }
        if (cur_scale_inv == 1.0f && !used_unscaled) {
          used_unscaled = true;
          local_track_peak = true;
#pragma unroll
          for (int reg = 0; reg < Regions; ++reg) {
            const int base = reg * 4;
            peak_smem[tid][base + 0] = fmaxf(peak_smem[tid][base + 0], fabsf(acc[reg][0]));
            peak_smem[tid][base + 1] = fmaxf(peak_smem[tid][base + 1], fabsf(acc[reg][1]));
            peak_smem[tid][base + 2] = fmaxf(peak_smem[tid][base + 2], fabsf(acc[reg][2]));
            peak_smem[tid][base + 3] = fmaxf(peak_smem[tid][base + 3], fabsf(acc[reg][3]));
          }
        }
#pragma unroll
        for (int reg = 0; reg < Regions; ++reg) {
          w0_cur[reg] = w0_nxt[reg];
          w1_cur[reg] = w1_nxt[reg];
          s0_cur[reg] = s0_nxt[reg];
          s1_cur[reg] = s1_nxt[reg];
        }
      }
    }
  }

  if (use_f64) {
    if constexpr (kWarpsK > 1) {
      static_assert(sizeof(x_smem) >= static_cast<std::size_t>(4 * 32 * 4) * sizeof(Sm86Dd));
    }
    Sm86FallbackWholeRowDD<kAtoms, Regions, kWarpsN, kWarpsK>(a, &x_smem[0][0][0]);
    return;
  }

  const bool any_track_peak = (__syncthreads_or(local_track_peak ? 1 : 0) != 0);
  if constexpr (kWarpsK > 1) {
    static_assert(sizeof(x_smem) >= static_cast<std::size_t>(4 * Regions * 32 * 4) * sizeof(float));
    auto* const red = reinterpret_cast<float*>(&x_smem[0][0][0]);
    const std::uint32_t slot = ((wk * static_cast<std::uint32_t>(kWarpsN)) + wn) *
                               static_cast<std::uint32_t>(Regions) * 32U * 4U;
#pragma unroll
    for (int reg = 0; reg < Regions; ++reg) {
      float* const dst = red + slot + (static_cast<std::uint32_t>(reg) * 128U) + (lane * 4U);
      dst[0] = acc[reg][0];
      dst[1] = acc[reg][1];
      dst[2] = acc[reg][2];
      dst[3] = acc[reg][3];
    }
    __syncthreads();
    if (wk == 0U) {
#pragma unroll
      for (int k_id = 1; k_id < kWarpsK; ++k_id) {
        const std::uint32_t src_warp =
            (static_cast<std::uint32_t>(k_id) * static_cast<std::uint32_t>(kWarpsN)) + wn;
        const std::uint32_t src_slot = src_warp * static_cast<std::uint32_t>(Regions) * 32U * 4U;
        const std::uint32_t src_tid = (src_warp << 5U) + lane;
#pragma unroll
        for (int reg = 0; reg < Regions; ++reg) {
          const float* const src =
              red + src_slot + (static_cast<std::uint32_t>(reg) * 128U) + (lane * 4U);
          acc[reg][0] += src[0];
          acc[reg][1] += src[1];
          acc[reg][2] += src[2];
          acc[reg][3] += src[3];
          if (any_track_peak) {
            const int base = reg * 4;
            peak_smem[tid][base + 0] =
                fmaxf(fmaxf(peak_smem[tid][base + 0], peak_smem[src_tid][base + 0]),
                      fabsf(acc[reg][0]));
            peak_smem[tid][base + 1] =
                fmaxf(fmaxf(peak_smem[tid][base + 1], peak_smem[src_tid][base + 1]),
                      fabsf(acc[reg][1]));
            peak_smem[tid][base + 2] =
                fmaxf(fmaxf(peak_smem[tid][base + 2], peak_smem[src_tid][base + 2]),
                      fabsf(acc[reg][2]));
            peak_smem[tid][base + 3] =
                fmaxf(fmaxf(peak_smem[tid][base + 3], peak_smem[src_tid][base + 3]),
                      fabsf(acc[reg][3]));
          }
        }
      }
    }
  }

  const auto write_out = [&](std::uint32_t col, std::uint32_t m, float v0, float v1_glu) {
    if (col >= a.outputs || m >= a.rows) return;
    if constexpr (Regions == 2) {
      a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + col] =
          Sm86Glu(a.glu, v0, v1_glu, a.limit);
    } else {
      float out = v0;
      if (a.c != nullptr) {
        out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(m) * a.c_stride) + col]);
      }
      if (a.relu2) {
        out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
      }
      a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + col] = out;
    }
  };

  const std::uint32_t col0 = n0 + g;
  const std::uint32_t col1 = n0 + g + 8U;
  if (!any_track_peak) {
    if (wk == 0U) {
      if constexpr (Regions == 2) {
        write_out(col0, m0, acc[0][0], acc[1][0]);
        write_out(col0, m1, acc[0][1], acc[1][1]);
        write_out(col1, m0, acc[0][2], acc[1][2]);
        write_out(col1, m1, acc[0][3], acc[1][3]);
      } else {
        write_out(col0, m0, acc[0][0], 0.0f);
        write_out(col0, m1, acc[0][1], 0.0f);
        write_out(col1, m0, acc[0][2], 0.0f);
        write_out(col1, m1, acc[0][3], 0.0f);
      }
    }
    return;
  }

  std::uint32_t cancel_bits = 0U;
  if (wk == 0U) {
    const auto check_cancel = [&](std::uint32_t col, std::uint32_t m, float v, float p) {
      if (col >= a.outputs || m >= a.rows) return false;
      return !isfinite(v) || (p > 0.0f && fabsf(v) < (p * kCancelRelThresh));
    };
#pragma unroll
    for (int reg = 0; reg < Regions; ++reg) {
      const int base = reg * 4;
      if (check_cancel(col0, m0, acc[reg][0], peak_smem[tid][base + 0])) cancel_bits |= 1U;
      if (check_cancel(col0, m1, acc[reg][1], peak_smem[tid][base + 1])) cancel_bits |= 2U;
      if (check_cancel(col1, m0, acc[reg][2], peak_smem[tid][base + 2])) cancel_bits |= 4U;
      if (check_cancel(col1, m1, acc[reg][3], peak_smem[tid][base + 3])) cancel_bits |= 8U;
    }
    // Skip writing any cancelled (col, m) so in-place residual (a.c == a.y) is
    // not clobbered before Sm86RepairOutputsDD reads a.c once.
    if constexpr (Regions == 2) {
      if ((cancel_bits & 1U) == 0U) write_out(col0, m0, acc[0][0], acc[1][0]);
      if ((cancel_bits & 2U) == 0U) write_out(col0, m1, acc[0][1], acc[1][1]);
      if ((cancel_bits & 4U) == 0U) write_out(col1, m0, acc[0][2], acc[1][2]);
      if ((cancel_bits & 8U) == 0U) write_out(col1, m1, acc[0][3], acc[1][3]);
    } else {
      if ((cancel_bits & 1U) == 0U) write_out(col0, m0, acc[0][0], 0.0f);
      if ((cancel_bits & 2U) == 0U) write_out(col0, m1, acc[0][1], 0.0f);
      if ((cancel_bits & 4U) == 0U) write_out(col1, m0, acc[0][2], 0.0f);
      if ((cancel_bits & 8U) == 0U) write_out(col1, m1, acc[0][3], 0.0f);
    }
  }
  if (__syncthreads_or(cancel_bits != 0U ? 1 : 0) == 0) {
    return;
  }

  // Repair ONLY the triggered (col, m) outputs cooperatively across all 128
  // threads in 106-bit double-double.
  auto* const repair_mask = reinterpret_cast<std::uint32_t*>(&x_smem[0][0][0]);
  if (tid < kTileOut) {
    repair_mask[tid] = 0U;
  }
  __syncthreads();
  if (cancel_bits != 0U) {
    const std::uint32_t c0_local = (wn * 16U) + g;
    const std::uint32_t c1_local = c0_local + 8U;
    std::uint32_t mask0 = 0U;
    if ((cancel_bits & 1U) != 0U) mask0 |= (1U << m0);
    if ((cancel_bits & 2U) != 0U) mask0 |= (1U << m1);
    if (mask0 != 0U) atomicOr(&repair_mask[c0_local], mask0);
    std::uint32_t mask1 = 0U;
    if ((cancel_bits & 4U) != 0U) mask1 |= (1U << m0);
    if ((cancel_bits & 8U) != 0U) mask1 |= (1U << m1);
    if (mask1 != 0U) atomicOr(&repair_mask[c1_local], mask1);
  }
  __syncthreads();
  auto* const warp_red = reinterpret_cast<Sm86Dd*>(&x_smem[0][0][0]) + 16;
  Sm86RepairOutputsDD<kAtoms, Regions, kTileOut>(a, blockIdx.x * kTileOut, repair_mask, warp_red);
#else
  (void)a;
#endif
}

template <bool kAtoms, int Regions>
Status LaunchNvfp4Sm86SmallMMmaChunk(const Args& a, int sms, cudaStream_t s) {
  const auto launch_cfg = [&]<int kWarpsN, int kWarpsK>() -> Status {
    const dim3 grid(Blocks(a.outputs, static_cast<std::uint32_t>(kWarpsN * 16)));
    Nvfp4Sm86SmallMMmaKernel<kAtoms, Regions, kWarpsN, kWarpsK><<<grid, 128, 0, s>>>(a);
    return Launched(Regions == 2 ? "llmp.decode.nvfp4_sm86_mma_glu"
                                 : "llmp.decode.nvfp4_sm86_mma");
  };
  // Choose warp split to keep all SMs busy (>= 2 CTAs/SM where possible)
  // without blowing up L2 activation re-reads.
  const std::uint32_t target_ctas = static_cast<std::uint32_t>(sms * 2);
  if ((a.w.k % 512U) == 0U && Blocks(a.outputs, 32U) < target_ctas) {
    return launch_cfg.template operator()<1, 4>();
  }
  if ((a.w.k % 256U) == 0U && Blocks(a.outputs, 64U) < target_ctas) {
    return launch_cfg.template operator()<2, 2>();
  }
  return launch_cfg.template operator()<4, 1>();
}

inline constexpr int kNvInt8BM = 128;
inline constexpr int kNvInt8BMSmall = 64;
inline constexpr int kNvInt8BN = 128;
inline constexpr int kNvInt8BK = 64;  // 4 NVFP4 16-element scale blocks per stage
inline constexpr int kNvInt8Threads = 256;
inline constexpr int kNvInt8CodeStride = 32;  // 64 4-bit codes = 32 bytes
inline constexpr int kNvInt8ScaleBlocks = 4;  // 64 / 16 = 4 scale blocks per stage

template <int kBM, int kBN, int kStages>
constexpr std::uint32_t Nvfp4Int8PipeSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kNvInt8BK) +
                                    (kStages * kBN * kNvInt8CodeStride) +
                                    (kStages * kBN * kNvInt8ScaleBlocks * sizeof(float)) +
                                    (kStages * kBM * sizeof(float)));
}

std::uint32_t Nvfp4Int8PipeL2Group(std::uint32_t grid_m, std::uint32_t bm, std::uint32_t k) {
  static std::atomic<std::uint64_t> l2_cache[16] = {};
  std::uint64_t l2_bytes = 0;
  int device = 0;
  if (cudaGetDevice(&device) == cudaSuccess && device >= 0) {
    std::uint64_t cached = device < 16 ? l2_cache[device].load(std::memory_order_relaxed) : 0U;
    if (cached == 0U) {
      int l2 = 0;
      if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) != cudaSuccess || l2 < 0) {
        l2 = 0;
        (void)cudaGetLastError();
      }
      cached = static_cast<std::uint64_t>(l2) + 1U;
      if (device < 16) l2_cache[device].store(cached, std::memory_order_relaxed);
    }
    l2_bytes = cached - 1U;
  }
  const std::uint64_t budget = l2_bytes > 0U ? (l2_bytes * 2U) / 3U : (16ULL << 20U);
  const std::uint64_t tile_bytes = static_cast<std::uint64_t>(bm) * k;
  const std::uint32_t from_l2 =
      tile_bytes > 0U
          ? static_cast<std::uint32_t>(std::min<std::uint64_t>(grid_m, budget / tile_bytes))
          : grid_m;
  return std::max(std::min(grid_m, 4U), from_l2);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(LLMP_PRECISION_E2M1_CVT)
__device__ __forceinline__ void NvInt8CpAsync16(void* to, const void* from) {
  const auto at = static_cast<std::uint32_t>(__cvta_generic_to_shared(to));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(at), "l"(from) : "memory");
}
__device__ __forceinline__ void NvInt8CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" : : : "memory");
}
template <int kPending>
__device__ __forceinline__ void NvInt8CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kPending) : "memory");
}
__device__ __forceinline__ void NvInt8LdMatrix2(std::uint32_t (&r)[2], const void* p) {
  const auto at = static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(at));
}
__device__ __forceinline__ void NvInt8Mma8816(int (&d)[2], std::uint32_t a, std::uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
      "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
      : "=r"(d[0]), "=r"(d[1])
      : "r"(a), "r"(b), "r"(d[0]), "r"(d[1]));
}

constexpr std::uint32_t PackInt8x4(std::int8_t b0, std::int8_t b1, std::int8_t b2, std::int8_t b3) {
  return static_cast<std::uint32_t>(static_cast<std::uint8_t>(b0)) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(b1)) << 8U) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(b2)) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(b3)) << 24U);
}

inline constexpr std::uint32_t kE2m1MagSelMask = PackNibbles4(7U, 7U, 7U, 7U);
inline constexpr std::uint32_t kE2m1SignMask4 = PackNibbles4(8U, 8U, 8U, 8U);
inline constexpr std::uint32_t kE2m1SignPermBase = PackNibbles4(0U, 1U, 2U, 3U);
inline constexpr std::uint32_t kE2m1PosLo = PackInt8x4(0, 1, 2, 3);
inline constexpr std::uint32_t kE2m1PosHi = PackInt8x4(4, 6, 8, 12);
inline constexpr std::uint32_t kE2m1NegLo = PackInt8x4(0, -1, -2, -3);
inline constexpr std::uint32_t kE2m1NegHi = PackInt8x4(-4, -6, -8, -12);

// Exact 2*E2M1 -> 4 packed signed int8 weights in [-12, +12]:
// {0, +1, +2, +3, +4, +6, +8, +12} and {0, -1, -2, -3, -4, -6, -8, -12}.
// 4 integer ops (3 PRMT + 1 mask/shift), zero LUT loads, exact on -0.0.
__device__ __forceinline__ std::uint32_t DecodeE2m1x4S8(std::uint32_t p16) {
  const std::uint32_t sel = p16 & kE2m1MagSelMask;
  const std::uint32_t pos = __byte_perm(kE2m1PosLo, kE2m1PosHi, sel);
  const std::uint32_t neg = __byte_perm(kE2m1NegLo, kE2m1NegHi, sel);
  return __byte_perm(pos, neg, kE2m1SignPermBase | ((p16 & kE2m1SignMask4) >> 1U));
}

__device__ __forceinline__ float NvInt8RowScale(const Operand& p, std::uint32_t row) {
  if (p.tensor_scale == nullptr) return 1.0f;
  return p.rows_per_scale > 0U ? __ldg(p.tensor_scale + (row / p.rows_per_scale))
                               : __ldg(p.tensor_scale);
}

// Threshold above which (Ue4m3 <= 448) * tensor_scale could overflow F32:
// 448 * 2^118 < 1.5e38 < FLT_MAX. When |ts| > 2^118, pre-scale by ts * 2^-9
// in the K-loop and restore the exact 512.0f factor in the epilogue.
inline constexpr float kNvInt8MaxDirectTs = 0x1.0p118f;

__device__ __forceinline__ float NvInt8EpilogueScale(const Operand& p, std::uint32_t row) {
  const float rs = NvInt8RowScale(p, row);
  return fabsf(rs) > kNvInt8MaxDirectTs ? 512.0f : 1.0f;
}
#endif

// Quantize rows x k activations (F32 or BF16) into per-BK=64 signed INT8 + float
// block scale d = amax * (0.5f / 127.0f), folding the 0.5x factor for 2*E2M1.
// 16 threads per 64-element block (single pass, 4 elements/thread, 16 blocks/CTA):
// isolates channel outliers to a single 64-element block, propagates NaN via d_out,
// and guards tiny/subnormal amax against 127/amax -> +Inf wrap-around.
template <bool kBf16In>
__global__ void __launch_bounds__(256)
    QuantizeNvfp4Int8Kernel(const float* __restrict__ x_f32,
                            const __nv_bfloat16* __restrict__ x_bf16, std::uint64_t x_stride,
                            std::uint32_t rows, std::uint32_t k, std::uint32_t* __restrict__ q_out,
                            float* __restrict__ d_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(LLMP_PRECISION_E2M1_CVT)
  const std::uint32_t blocks_per_row = k >> 6U;  // K / 64
  const std::uint64_t total_blocks = static_cast<std::uint64_t>(rows) * blocks_per_row;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t local_blk = tid >> 4U;  // 0..15
  const std::uint32_t sub = tid & 15U;        // 0..15 (4 consecutive elems each)

  for (std::uint64_t gblk = (static_cast<std::uint64_t>(blockIdx.x) * 16U) + local_blk;
       gblk < total_blocks; gblk += static_cast<std::uint64_t>(gridDim.x) * 16U) {
    const auto row = static_cast<std::uint32_t>(gblk / blocks_per_row);
    const auto blk = static_cast<std::uint32_t>(gblk % blocks_per_row);
    const std::uint32_t col = (blk << 6U) + (sub << 2U);

    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    float v3 = 0.0f;
    if constexpr (kBf16In) {
      const auto* const p = reinterpret_cast<const uint2*>(
          x_bf16 + (static_cast<std::uint64_t>(row) * x_stride) + col);
      const uint2 raw = __ldg(p);
      const auto* const h = reinterpret_cast<const __nv_bfloat16*>(&raw);
      v0 = __bfloat162float(h[0]);
      v1 = __bfloat162float(h[1]);
      v2 = __bfloat162float(h[2]);
      v3 = __bfloat162float(h[3]);
    } else {
      const float4 v = __ldg(reinterpret_cast<const float4*>(
          x_f32 + (static_cast<std::uint64_t>(row) * x_stride) + col));
      v0 = v.x;
      v1 = v.y;
      v2 = v.z;
      v3 = v.w;
    }

    int has_nan = (isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)) ? 1 : 0;
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    const unsigned sub_mask = 0xFFFFU << (tid & 16U);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, off, 16));
      has_nan |= __shfl_xor_sync(sub_mask, has_nan, off, 16);
    }

    const bool valid = (has_nan == 0) && (amax > 1e-30f) && isfinite(amax);
    const float inv_d = valid ? (127.0f / amax) : 0.0f;
    const float d =
        (has_nan != 0) ? nanf("") : (valid ? (amax * (0.5f / 127.0f)) : 0.0f);

    const auto quant = [&](float v) -> std::uint32_t {
      const int q = max(-127, min(127, __float2int_rn(v * inv_d)));
      return static_cast<std::uint32_t>(static_cast<std::int8_t>(q)) & 0xFFU;
    };
    const std::uint32_t packed =
        quant(v0) | (quant(v1) << 8U) | (quant(v2) << 16U) | (quant(v3) << 24U);
    q_out[(gblk << 4U) + sub] = packed;
    if (sub == 0U) {
      d_out[gblk] = d;
    }
  }
#else
  (void)x_f32;
  (void)x_bf16;
  (void)x_stride;
  (void)rows;
  (void)k;
  (void)q_out;
  (void)d_out;
#endif
}

// Pre-Blackwell (sm_80..89) packed-INT8 (2*E2M1) Tensor-Core dense prefill pipe
// for NVFP4 (split and scale_atoms). Uses per-BK=64 block INT8 activations
// (isolating channel outliers to 64-element blocks) + exact integer 2*E2M1
// weights with mma.sync.m8n8k16.s32.s8.s8.s32 and pre-decoded float B scales.
template <int kBM, int kBN, int kStages, bool kAtoms, bool kGlu = false, int kMinBlocks = 1>
__global__ void __launch_bounds__(kNvInt8Threads, kMinBlocks)
    Nvfp4Sm86Int8DensePipeKernel(const Args a, const std::uint8_t* __restrict__ a_q8,
                                 const float* __restrict__ a_d, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(LLMP_PRECISION_E2M1_CVT)
  constexpr int kMt = (kBM / 2) / 16;  // 4 for BM=128, 2 for BM=64
  constexpr int kNt = (kBN / 4) / 8;   // 4 (32 cols/warp)

  extern __shared__ __align__(16) std::uint8_t pipe_smem[];
  std::uint8_t* const as_base = pipe_smem;
  std::uint8_t* const bc_base = as_base + (kStages * kBM * kNvInt8BK);
  auto* const bsf_base = reinterpret_cast<float*>(bc_base + (kStages * kBN * kNvInt8CodeStride));
  float* const ad_base = bsf_base + (kStages * kBN * kNvInt8ScaleBlocks);

  const auto as_stage = [&](int stage) -> std::uint8_t* {
    return as_base + (stage * kBM * kNvInt8BK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return bc_base + (stage * kBN * kNvInt8CodeStride);
  };
  const auto bsf_stage = [&](int stage) -> float* {
    return bsf_base + (stage * kBN * kNvInt8ScaleBlocks);
  };
  const auto ad_stage = [&](int stage) -> float* { return ad_base + (stage * kBM); };

  const Operand& w = a.w;
  const std::uint32_t grid_n = gridDim.x;
  const std::uint32_t grid_m = gridDim.y;
  const std::uint32_t linear = (blockIdx.y * grid_n) + blockIdx.x;
  const std::uint32_t tiles_per_group = l2_group * grid_n;
  const std::uint32_t group_id = linear / tiles_per_group;
  const std::uint32_t first_m = group_id * l2_group;
  const std::uint32_t group_m = min(grid_m - first_m, l2_group);
  const std::uint32_t in_group = linear % tiles_per_group;
  const std::uint32_t tile_m = first_m + (in_group % group_m);
  const std::uint32_t tile_n = in_group / group_m;

  const std::uint32_t m0 = tile_m * static_cast<std::uint32_t>(kBM);
  const std::uint32_t n0 = tile_n * static_cast<std::uint32_t>(kGlu ? (kBN / 2) : kBN);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;  // 0..1
  const std::uint32_t wn = warp_id & 3U;   // 0..3
  const std::uint32_t g = lane >> 2U;      // 0..7
  const std::uint32_t q = lane & 3U;       // 0..3

  const std::uint32_t steps = w.k / static_cast<std::uint32_t>(kNvInt8BK);
  const std::uint32_t k_blocks = w.k / kNvfp4Block;

  // A loader geometry: kBK=64 bytes = 4 chunks of 16B/row -> 64 rows/pass.
  const std::uint32_t arow0 = tid >> 2U;  // 0..63
  const std::uint32_t acol16 = tid & 3U;  // 0..3
  const bool a_full = (m0 + static_cast<std::uint32_t>(kBM)) <= a.rows;
  const std::uint8_t* const a_base_ptr =
      a_q8 + (static_cast<std::uint64_t>(m0 + arow0) * w.k) + (acol16 * 16U);
  const std::uint64_t a_stride64 = static_cast<std::uint64_t>(64U) * w.k;

  // B loader geometry: 2 threads/row (br = tid >> 1, half = tid & 1), 1 x 16B copy/thread.
  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const bool b_up = kGlu && ((br & 16U) != 0U);
  const std::uint32_t bn = kGlu ? (n0 + ((br >> 5U) * 16U) + (br & 15U)) : (n0 + br);
  const bool b_live = bn < a.outputs;
  const Operand& bw_op = b_up ? a.w2 : a.w;
  const std::uint32_t b_row = (b_up ? a.first2 : a.first) + (b_live ? bn : 0U);
  const std::uint8_t* const b_row_data =
      bw_op.data + (static_cast<std::uint64_t>(b_row) * bw_op.row_bytes);
  const float b_ts_raw = b_live ? NvInt8RowScale(bw_op, b_row) : 0.0f;
  const float b_ts_eff = (fabsf(b_ts_raw) > kNvInt8MaxDirectTs) ? (b_ts_raw * 0x1.0p-9f) : b_ts_raw;
  const bool b_aligned16 = ((reinterpret_cast<std::uintptr_t>(bw_op.data) & 15U) == 0U) &&
                           ((bw_op.row_bytes & 15U) == 0U);

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * static_cast<std::uint32_t>(kNvInt8BK);
    // 1. B raw 4-bit codes via cp.async.cg (XOR-swizzled by (br >> 2) & 1).
    const std::uint32_t swz_half = half ^ ((br >> 2U) & 1U);
    std::uint8_t* const b_dst = bc_stage(stage) + (br * kNvInt8CodeStride) + (swz_half * 16U);
    if (b_live) {
      const std::uint8_t* const b_src = b_row_data + (st * 32U) + (half * 16U);
      if (b_aligned16) {
        NvInt8CpAsync16(b_dst, b_src);
      } else {
        const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b_src));
        const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
        *reinterpret_cast<uint2*>(b_dst) = lo;
        *reinterpret_cast<uint2*>(b_dst + 8U) = hi;
      }
    } else {
      *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
    }
    // 2. A INT8 tile into XOR-swizzled smem via cp.async.cg.
    std::uint8_t* const a_stage = as_stage(stage);
    constexpr int kARows = kBM / 64;
    const std::uint8_t* a_src = a_base_ptr + k0;
    if (a_full) {
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 64U);
        const std::uint32_t s_c16 = acol16 ^ ((r >> 1U) & 3U);
        NvInt8CpAsync16(a_stage + (r * kNvInt8BK) + (s_c16 * 16U), a_src);
        a_src += a_stride64;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 64U);
        const std::uint32_t s_c16 = acol16 ^ ((r >> 1U) & 3U);
        std::uint8_t* const a_dst = a_stage + (r * kNvInt8BK) + (s_c16 * 16U);
        if (m0 + r < a.rows) {
          NvInt8CpAsync16(a_dst, a_src);
        } else {
          *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
        }
        a_src += a_stride64;
      }
    }
    NvInt8CpAsyncCommit();
    // 3. B block scales (half == 0) and A stage scales (half == 1).
    if (half == 0U) {
      float2 f01 = make_float2(0.0f, 0.0f);
      float2 f23 = make_float2(0.0f, 0.0f);
      if (b_live) {
        const std::uint32_t seg0 = st * 4U;
        const std::uint8_t* const sp =
            kAtoms ? (bw_op.scales + AtomOffset(b_row, seg0, k_blocks))
                   : (bw_op.scales + (static_cast<std::uint64_t>(b_row) * k_blocks) + seg0);
        std::uint32_t sc_word = 0U;
        if ((reinterpret_cast<std::uintptr_t>(sp) & 3U) == 0U) {
          sc_word = __ldg(reinterpret_cast<const std::uint32_t*>(sp));
        } else {
          sc_word = Byte(sp) | (Byte(sp + 1U) << 8U) | (Byte(sp + 2U) << 16U) |
                    (Byte(sp + 3U) << 24U);
        }
        f01 = Ue4m3x2ToFloat2(sc_word & 0xFFFFU);
        f23 = Ue4m3x2ToFloat2(sc_word >> 16U);
      }
      float* const bsf = bsf_stage(stage);
      bsf[(0 * kBN) + br] = f01.x * b_ts_eff;
      bsf[(1 * kBN) + br] = f01.y * b_ts_eff;
      bsf[(2 * kBN) + br] = f23.x * b_ts_eff;
      bsf[(3 * kBN) + br] = f23.y * b_ts_eff;
    } else if (br < static_cast<std::uint32_t>(kBM)) {
      ad_stage(stage)[br] =
          (m0 + br < a.rows) ? __ldg(a_d + (static_cast<std::uint64_t>(m0 + br) * steps) + st)
                             : 0.0f;
    }
  };

  float c[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int l = 0; l < 4; ++l) c[mt][nt][l] = 0.0f;

  // Prologue: prime kStages - 1 stages in flight.
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_loads(static_cast<std::uint32_t>(s), s);
    } else {
      NvInt8CpAsyncCommit();
    }
  }

  const std::uint32_t row_b_base = (wn * static_cast<std::uint32_t>(kBN / 4)) + g;
  const std::uint32_t b_swz = ((row_b_base >> 2U) & 1U) * 16U;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_r_swz = (a_row_base >> 1U) & 3U;

  for (std::uint32_t st = 0; st < steps; ++st) {
    NvInt8CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    if (nxt_st < steps) {
      issue_loads(nxt_st, static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages)));
    } else {
      NvInt8CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const std::uint8_t* const a_cur = as_stage(cur);
    const std::uint8_t* const bc_cur = bc_stage(cur);
    const float* const bsf_cur = bsf_stage(cur);
    const float* const ad_cur = ad_stage(cur);

    float da0[kMt];
    float da1[kMt];
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t r0 =
          (wm * static_cast<std::uint32_t>(kBM / 2)) + (static_cast<std::uint32_t>(mt) * 16U) + g;
      da0[mt] = ad_cur[r0];
      da1[mt] = ad_cur[r0 + 8U];
    }

#pragma unroll 1
    for (int sb = 0; sb < 4; ++sb) {
      const std::uint32_t s_c16 = static_cast<std::uint32_t>(sb) ^ lane_r_swz;
      std::uint32_t af[2][2];
      NvInt8LdMatrix2(af[0], a_cur + (a_row_base * kNvInt8BK) + (s_c16 * 16U));

      const std::uint32_t boff = ((static_cast<std::uint32_t>(sb) * 8U) + (q * 2U)) ^ b_swz;
      std::uint32_t b[kNt];
      float2 bw[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t brow = row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
        const std::uint32_t p16 =
            *reinterpret_cast<const std::uint16_t*>(bc_cur + (brow * kNvInt8CodeStride) + boff);
        b[nt] = DecodeE2m1x4S8(p16);
        const std::uint32_t bcol = (wn * static_cast<std::uint32_t>(kBN / 4)) +
                                   (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        bw[nt] = *reinterpret_cast<const float2*>(bsf_cur + (sb * kBN) + bcol);
      }

#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          NvInt8LdMatrix2(af[(mt + 1) & 1],
                          a_cur +
                              ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) *
                               kNvInt8BK) +
                              (s_c16 * 16U));
        }
        int acc0[kNt][2];
        int acc1[kNt][2];
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          acc0[nt][0] = 0;
          acc0[nt][1] = 0;
          NvInt8Mma8816(acc0[nt], af[mt & 1][0], b[nt]);
          acc1[nt][0] = 0;
          acc1[nt][1] = 0;
          NvInt8Mma8816(acc1[nt], af[mt & 1][1], b[nt]);
        }
        const float d0 = da0[mt];
        const float d1 = da1[mt];
        const bool d0_nan = isnan(d0);
        const bool d1_nan = isnan(d1);
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          if (acc0[nt][0] != 0 || d0_nan) {
            c[mt][nt][0] = fmaf(__int2float_rn(acc0[nt][0]), d0 * bw[nt].x, c[mt][nt][0]);
          }
          if (acc0[nt][1] != 0 || d0_nan) {
            c[mt][nt][1] = fmaf(__int2float_rn(acc0[nt][1]), d0 * bw[nt].y, c[mt][nt][1]);
          }
          if (acc1[nt][0] != 0 || d1_nan) {
            c[mt][nt][2] = fmaf(__int2float_rn(acc1[nt][0]), d1 * bw[nt].x, c[mt][nt][2]);
          }
          if (acc1[nt][1] != 0 || d1_nan) {
            c[mt][nt][3] = fmaf(__int2float_rn(acc1[nt][1]), d1 * bw[nt].y, c[mt][nt][3]);
          }
        }
      }
    }
  }
  NvInt8CpAsyncWait<0>();
  __syncthreads();

  auto store_pair = [&](std::uint32_t row, std::uint32_t col, float v0, float v1) {
    if (row >= a.rows || col >= a.outputs) return;
    if (a.y_bf16 != nullptr) {
      auto* const dst =
          static_cast<__nv_bfloat16*>(a.y_bf16) + (static_cast<std::uint64_t>(row) * a.y_stride) +
          col;
      if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U)) {
        const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(v0, v1));
        std::uint32_t packed = 0U;
        std::memcpy(&packed, &b2, sizeof(packed));
        *reinterpret_cast<std::uint32_t*>(dst) = packed;
      } else {
        dst[0] = __float2bfloat16(v0);
        if (col + 1U < a.outputs) dst[1] = __float2bfloat16(v1);
      }
    } else {
      float* const dst = a.y + (static_cast<std::uint64_t>(row) * a.y_stride) + col;
      if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
      } else {
        dst[0] = v0;
        if (col + 1U < a.outputs) dst[1] = v1;
      }
    }
  };

  if constexpr (kGlu) {
#pragma unroll
    for (int nt = 0; nt < kNt / 2; ++nt) {
      const std::uint32_t col = n0 + (wn * static_cast<std::uint32_t>(kBN / 8)) +
                                (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
      const float rsg0 = (col < a.outputs) ? NvInt8EpilogueScale(a.w, a.first + col) : 1.0f;
      const float rsg1 = (col + 1U < a.outputs) ? NvInt8EpilogueScale(a.w, a.first + col + 1U) : 1.0f;
      const float rsu0 = (col < a.outputs) ? NvInt8EpilogueScale(a.w2, a.first2 + col) : 1.0f;
      const float rsu1 = (col + 1U < a.outputs) ? NvInt8EpilogueScale(a.w2, a.first2 + col + 1U) : 1.0f;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                                 (static_cast<std::uint32_t>(mt) * 16U) + g;
        store_pair(r0, col,
                   Sm86Glu(a.glu, c[mt][nt][0] * rsg0, c[mt][nt + (kNt / 2)][0] * rsu0, a.limit),
                   Sm86Glu(a.glu, c[mt][nt][1] * rsg1, c[mt][nt + (kNt / 2)][1] * rsu1, a.limit));
        store_pair(r0 + 8U, col,
                   Sm86Glu(a.glu, c[mt][nt][2] * rsg0, c[mt][nt + (kNt / 2)][2] * rsu0, a.limit),
                   Sm86Glu(a.glu, c[mt][nt][3] * rsg1, c[mt][nt + (kNt / 2)][3] * rsu1, a.limit));
      }
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t col = n0 + (wn * static_cast<std::uint32_t>(kBN / 4)) +
                                (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
      const float rs0 = (col < a.outputs) ? NvInt8EpilogueScale(w, a.first + col) : 1.0f;
      const float rs1 = (col + 1U < a.outputs) ? NvInt8EpilogueScale(w, a.first + col + 1U) : 1.0f;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                                 (static_cast<std::uint32_t>(mt) * 16U) + g;
        store_pair(r0, col, c[mt][nt][0] * rs0, c[mt][nt][1] * rs1);
        store_pair(r0 + 8U, col, c[mt][nt][2] * rs0, c[mt][nt][3] * rs1);
      }
    }
  }
#else
  (void)a;
  (void)a_q8;
  (void)a_d;
  (void)l2_group;
#endif
}

template <int kBM, int kStages, bool kAtoms, bool kGlu = false, int kMinBlocks = 1>
bool LaunchNvfp4Int8PipeInst(const Args& a, const std::uint8_t* a_q8, const float* a_d,
                             cudaStream_t s) {
  constexpr std::uint32_t kSmem = Nvfp4Int8PipeSharedBytes<kBM, kNvInt8BN, kStages>();
  if (static_cast<std::uint64_t>(kSmem) > QueryBlockSharedBytes()) {
    return false;
  }
  if constexpr (kStages >= 3 && kMinBlocks >= 2) {
    static std::atomic<int> carveout[16] = {};
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess && device >= 0 && device < 16 &&
        carveout[device].load(std::memory_order_relaxed) == 0) {
      (void)cudaFuncSetAttribute(
          Nvfp4Sm86Int8DensePipeKernel<kBM, kNvInt8BN, kStages, kAtoms, kGlu, kMinBlocks>,
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaGetLastError();
      carveout[device].store(1, std::memory_order_relaxed);
    }
  }
  const dim3 grid(Blocks(a.outputs, static_cast<std::uint32_t>(kGlu ? (kNvInt8BN / 2) : kNvInt8BN)),
                  Blocks(a.rows, static_cast<std::uint32_t>(kBM)));
  const std::uint32_t l2_group =
      Nvfp4Int8PipeL2Group(grid.y, static_cast<std::uint32_t>(kBM), a.w.k);
  Nvfp4Sm86Int8DensePipeKernel<kBM, kNvInt8BN, kStages, kAtoms, kGlu, kMinBlocks>
      <<<grid, kNvInt8Threads, kSmem, s>>>(a, a_q8, a_d, l2_group);
  return true;
}

template <bool kAtoms, bool kGlu = false>
std::optional<Status> LaunchNvfp4Int8PipeKind(const Args& a, const std::uint8_t* a_q8,
                                              const float* a_d, cudaStream_t s) {
  const std::uint32_t sms = static_cast<std::uint32_t>(std::max(QueryDeviceSms(), 1));
  const std::uint32_t tiles128 =
      Blocks(a.rows, static_cast<std::uint32_t>(kNvInt8BM)) *
      Blocks(a.outputs, static_cast<std::uint32_t>(kGlu ? (kNvInt8BN / 2) : kNvInt8BN));
  const char* const name =
      kGlu ? "llmp.decode.nvfp4_sm86_int8_pipe_glu" : "llmp.decode.nvfp4_sm86_int8_pipe";
  if (a.rows <= 256U || tiles128 < sms * 2U) {
    if (LaunchNvfp4Int8PipeInst<kNvInt8BMSmall, 3, kAtoms, kGlu, 2>(a, a_q8, a_d, s) ||
        LaunchNvfp4Int8PipeInst<kNvInt8BMSmall, 2, kAtoms, kGlu, 2>(a, a_q8, a_d, s)) {
      return Launched(name);
    }
  }
  if (LaunchNvfp4Int8PipeInst<kNvInt8BM, 3, kAtoms, kGlu, 2>(a, a_q8, a_d, s) ||
      LaunchNvfp4Int8PipeInst<kNvInt8BM, 2, kAtoms, kGlu, 2>(a, a_q8, a_d, s)) {
    return Launched(name);
  }
  return std::nullopt;
}

inline constexpr int kNvBf16BM = 128;
inline constexpr int kNvBf16BMSmall = 64;
inline constexpr int kNvBf16BN = 128;
inline constexpr int kNvBf16BK = 64;  // 4 NVFP4 16-element scale blocks per stage
inline constexpr int kNvBf16Threads = 256;
inline constexpr int kNvBf16CodeStride = 32;  // 64 4-bit codes = 32 bytes

template <int kBM, int kBN, int kStages>
constexpr std::uint32_t Nvfp4Bf16PipeSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kNvBf16BK * sizeof(__nv_bfloat16)) +
                                    (kStages * kBN * kNvBf16CodeStride) +
                                    (kStages * kBN * sizeof(std::uint32_t)));
}

std::uint32_t Nvfp4Bf16PipeL2Group(std::uint32_t grid_m, std::uint32_t bm, std::uint32_t k) {
  static std::atomic<std::uint64_t> l2_cache[16] = {};
  std::uint64_t l2_bytes = 0;
  int device = 0;
  if (cudaGetDevice(&device) == cudaSuccess && device >= 0) {
    std::uint64_t cached = device < 16 ? l2_cache[device].load(std::memory_order_relaxed) : 0U;
    if (cached == 0U) {
      int l2 = 0;
      if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) != cudaSuccess || l2 < 0) {
        l2 = 0;
        (void)cudaGetLastError();
      }
      cached = static_cast<std::uint64_t>(l2) + 1U;
      if (device < 16) l2_cache[device].store(cached, std::memory_order_relaxed);
    }
    l2_bytes = cached - 1U;
  }
  const std::uint64_t budget = l2_bytes > 0U ? (l2_bytes * 2U) / 3U : (16ULL << 20U);
  const std::uint64_t tile_bytes = static_cast<std::uint64_t>(bm) * k * sizeof(__nv_bfloat16);
  const std::uint32_t from_l2 =
      tile_bytes > 0U
          ? static_cast<std::uint32_t>(std::min<std::uint64_t>(grid_m, budget / tile_bytes))
          : grid_m;
  return std::max(std::min(grid_m, 4U), from_l2);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void NvBf16CpAsync16(void* to, const void* from) {
  const auto at = static_cast<std::uint32_t>(__cvta_generic_to_shared(to));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(at), "l"(from) : "memory");
}

__device__ __forceinline__ void NvBf16CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" : : : "memory");
}

template <int kPending>
__device__ __forceinline__ void NvBf16CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kPending) : "memory");
}

__device__ __forceinline__ void NvBf16LdMatrix4(std::uint32_t (&d)[4], const void* p) {
  const auto addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(addr));
}

__device__ __forceinline__ void NvBf16Mma16816(float (&d)[4], const std::uint32_t (&a)[4],
                                               std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint32_t NvBf16Pack2(float lo, float hi) {
  const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(lo, hi));
  std::uint32_t out = 0U;
  std::memcpy(&out, &b2, sizeof(out));
  return out;
}

__device__ __forceinline__ float NvBf16Ue4m3ToFloat(std::uint32_t sb) {
  if (sb < 0x7FU) {
    const std::uint16_t h_bits = static_cast<std::uint16_t>(sb << 7U);
    __half h;
    std::memcpy(&h, &h_bits, sizeof(h));
    return __half2float(h) * 256.0f;
  }
  return Ue4m3(sb);
}

// Exact E2M1 byte (2 nibbles) -> BF16x2 after applying block scale FIRST, then
// tensor scale, before rounding to BF16, matching DequantNvfp4PackedKernel
// bit-for-bit (prevents block_scale * tensor_scale F32 overflow to +inf when
// e2m1 * block_scale * tensor_scale is finite, e.g. 0.5 * 128 * 2^121 = 2^127).
__device__ __forceinline__ std::uint32_t NvBf16DecodeE2m1Pair(std::uint32_t byte_val, float sb_f,
                                                              float ts) {
  const std::uint32_t sel = (byte_val & 0x07U) | ((byte_val & 0x70U) << 4U);
  const std::uint32_t lo = __byte_perm(kNvBf16E2m1Lo0, kNvBf16E2m1Lo1, sel);
  const std::uint32_t hi = __byte_perm(kNvBf16E2m1Hi0, kNvBf16E2m1Hi1, sel << 4U);
  const std::uint32_t sgn = ((byte_val << 12U) & 0x8000U) | ((byte_val << 24U) & kNvBf16SignHiMask);
  const std::uint32_t w_bits = lo | hi | sgn;
  const float w0 = __uint_as_float(w_bits << 16U);
  const float w1 = __uint_as_float(w_bits & kNvBf16Hi16Mask);
  return NvBf16Pack2((w0 * sb_f) * ts, (w1 * sb_f) * ts);
}

__device__ __forceinline__ float NvBf16RowScale(const Operand& p, std::uint32_t row) {
  if (p.tensor_scale == nullptr) return 1.0f;
  return p.rows_per_scale > 0U ? __ldg(p.tensor_scale + (row / p.rows_per_scale))
                               : __ldg(p.tensor_scale);
}
#endif

// Exact kBf16F32 NVFP4 dense prefill MMA pipe (plain GEMM and fused Gate+Up GLU)
// for kBf16Mma && !kHwFp4 GPUs. Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
// with XOR-swizzled cp.async SMEM staging (<= 42 KiB, 2 CTAs/SM) and exact
// register-direct PRMT + __hmul2 E2M1*UE4M3 -> BF16x2 weight unpacking.
template <int kBM, int kBN, int kStages, bool kAtoms, bool kBf16In, bool kGlu = false>
__global__ void __launch_bounds__(kNvBf16Threads, 2)
    Nvfp4Bf16DensePipeKernel(const Args a, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kMt = (kBM / 2) / 16;  // 4 for BM=128, 2 for BM=64
  constexpr int kNt = (kBN / 4) / 8;   // 4 (32 cols/warp)

  extern __shared__ __align__(16) std::uint8_t pipe_smem[];
  auto* const as_base = reinterpret_cast<__nv_bfloat16*>(pipe_smem);
  std::uint8_t* const bc_base =
      pipe_smem + (kStages * kBM * kNvBf16BK * sizeof(__nv_bfloat16));
  auto* const bsc_base =
      reinterpret_cast<std::uint32_t*>(bc_base + (kStages * kBN * kNvBf16CodeStride));

  const auto as_stage = [&](int stage) -> __nv_bfloat16* {
    return as_base + (stage * kBM * kNvBf16BK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return bc_base + (stage * kBN * kNvBf16CodeStride);
  };
  const auto bsc_stage = [&](int stage) -> std::uint32_t* {
    return bsc_base + (stage * kBN);
  };

  const Operand& w = a.w;
  const std::uint32_t grid_n = gridDim.x;
  const std::uint32_t grid_m = gridDim.y;
  const std::uint32_t linear = (blockIdx.y * grid_n) + blockIdx.x;
  const std::uint32_t tiles_per_group = l2_group * grid_n;
  const std::uint32_t group_id = linear / tiles_per_group;
  const std::uint32_t first_m = group_id * l2_group;
  const std::uint32_t group_m = min(grid_m - first_m, l2_group);
  const std::uint32_t in_group = linear % tiles_per_group;
  const std::uint32_t tile_m = first_m + (in_group % group_m);
  const std::uint32_t tile_n = in_group / group_m;

  const std::uint32_t m0 = tile_m * static_cast<std::uint32_t>(kBM);
  const std::uint32_t n0 = tile_n * static_cast<std::uint32_t>(kGlu ? (kBN / 2) : kBN);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;  // 0..1
  const std::uint32_t wn = warp_id & 3U;   // 0..3
  const std::uint32_t g = lane >> 2U;      // 0..7
  const std::uint32_t q = lane & 3U;       // 0..3

  const std::uint32_t steps = w.k / static_cast<std::uint32_t>(kNvBf16BK);
  const std::uint32_t k_blocks = w.k / kNvfp4Block;

  // B loader geometry: 2 threads/row (br = tid >> 1, half = tid & 1), 1 x 16B copy/thread.
  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const bool b_up = kGlu && ((br & 16U) != 0U);
  const std::uint32_t bn = kGlu ? (n0 + ((br >> 5U) * 16U) + (br & 15U)) : (n0 + br);
  const bool b_live = bn < a.outputs;
  const Operand& bw_op = b_up ? a.w2 : a.w;
  const std::uint32_t b_row = (b_up ? a.first2 : a.first) + (b_live ? bn : 0U);
  const std::uint8_t* const b_row_data =
      bw_op.data + (static_cast<std::uint64_t>(b_row) * bw_op.row_bytes);
  const bool b_aligned16 = ((reinterpret_cast<std::uintptr_t>(bw_op.data) & 15U) == 0U) &&
                           ((bw_op.row_bytes & 15U) == 0U);

  // A loader geometry (kBK=64: 8 chunks of 8 BF16s/row, or 16 chunks of 4 F32s/row).
  const std::uint32_t arow0 = kBf16In ? (tid >> 3U) : (tid >> 4U);
  const std::uint32_t acol8 = kBf16In ? (tid & 7U) : ((tid & 15U) >> 1U);
  const std::uint32_t acol_f32 = (tid & 15U) * 4U;
  const std::uint32_t sub4 = (tid & 1U) * 4U;
  const auto* const x_bf16 = static_cast<const __nv_bfloat16*>(a.x_bf16);
  const bool a_full = (m0 + static_cast<std::uint32_t>(kBM)) <= a.rows;
  const __nv_bfloat16* const a_bf16_base =
      kBf16In ? (x_bf16 + (static_cast<std::uint64_t>(m0 + arow0) * a.x_stride) + (acol8 * 8U))
              : nullptr;
  const std::uint64_t a_stride32 = static_cast<std::uint64_t>(32U) * a.x_stride;

  const std::uint32_t row_b_base = (wn * static_cast<std::uint32_t>(kBN / 4)) + g;
  const std::uint32_t b_swz = ((row_b_base >> 2U) & 1U) * 16U;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_c8 = lane >> 4U;
  const std::uint32_t lane_r7 = lane & 7U;

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * static_cast<std::uint32_t>(kNvBf16BK);
    // 1. B raw 4-bit codes via cp.async.cg (XOR-swizzled by (br >> 2) & 1).
    const std::uint32_t swz_half = half ^ ((br >> 2U) & 1U);
    std::uint8_t* const b_dst = bc_stage(stage) + (br * kNvBf16CodeStride) + (swz_half * 16U);
    if (b_live) {
      const std::uint8_t* const b_src = b_row_data + (st * 32U) + (half * 16U);
      if (b_aligned16) {
        NvBf16CpAsync16(b_dst, b_src);
      } else {
        const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b_src));
        const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
        *reinterpret_cast<uint2*>(b_dst) = lo;
        *reinterpret_cast<uint2*>(b_dst + 8U) = hi;
      }
    } else {
      *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
    }
    // 2. A BF16 tile into XOR-swizzled SMEM.
    __nv_bfloat16* const a_stage = as_stage(stage);
    if constexpr (kBf16In) {
      constexpr int kARows = kBM / 32;
      const __nv_bfloat16* a_src = a_bf16_base + k0;
      if (a_full) {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          NvBf16CpAsync16(a_stage + (r * kNvBf16BK) + (s_c8 * 8U), a_src);
          a_src += a_stride32;
        }
      } else {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          __nv_bfloat16* const a_dst = a_stage + (r * kNvBf16BK) + (s_c8 * 8U);
          if (m0 + r < a.rows) {
            NvBf16CpAsync16(a_dst, a_src);
          } else {
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
          }
          a_src += a_stride32;
        }
      }
    } else {
      constexpr int kARows = kBM / 16;
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 16U);
        const std::uint32_t s_c8 = acol8 ^ (r & 7U);
        __nv_bfloat16* const a_dst = a_stage + (r * kNvBf16BK) + (s_c8 * 8U) + sub4;
        if (m0 + r < a.rows) {
          const float4 v = __ldg(reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(m0 + r) * a.x_stride) + k0 + acol_f32));
          *reinterpret_cast<uint2*>(a_dst) =
              make_uint2(NvBf16Pack2(v.x, v.y), NvBf16Pack2(v.z, v.w));
        } else {
          *reinterpret_cast<uint2*>(a_dst) = make_uint2(0U, 0U);
        }
      }
    }
    NvBf16CpAsyncCommit();
    // 3. B block scales (4 raw UE4M3 bytes packed as uint32_t).
    if (half == 0U) {
      std::uint32_t sc_word = 0U;
      if (b_live) {
        const std::uint32_t seg0 = st * 4U;
        const std::uint8_t* const sp =
            kAtoms ? (bw_op.scales + AtomOffset(b_row, seg0, k_blocks))
                   : (bw_op.scales + (static_cast<std::uint64_t>(b_row) * k_blocks) + seg0);
        if ((reinterpret_cast<std::uintptr_t>(sp) & 3U) == 0U) {
          sc_word = __ldg(reinterpret_cast<const std::uint32_t*>(sp));
        } else {
          sc_word = Byte(sp) | (Byte(sp + 1U) << 8U) | (Byte(sp + 2U) << 16U) |
                    (Byte(sp + 3U) << 24U);
        }
      }
      bsc_stage(stage)[br] = sc_word;
    }
  };

  float rs[kNt];
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const std::uint32_t rb = row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
    const bool is_up = kGlu && ((rb & 16U) != 0U);
    const std::uint32_t bn_nt = kGlu ? (n0 + ((rb >> 5U) * 16U) + (rb & 15U)) : (n0 + rb);
    const Operand& op_nt = is_up ? a.w2 : a.w;
    rs[nt] = (bn_nt < a.outputs) ? NvBf16RowScale(op_nt, (is_up ? a.first2 : a.first) + bn_nt)
                                 : 0.0f;
  }

  float c[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int l = 0; l < 4; ++l) c[mt][nt][l] = 0.0f;

  // Prologue: prime kStages - 1 stages in flight.
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_loads(static_cast<std::uint32_t>(s), s);
    } else {
      NvBf16CpAsyncCommit();
    }
  }

  for (std::uint32_t st = 0; st < steps; ++st) {
    NvBf16CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    if (nxt_st < steps) {
      issue_loads(nxt_st, static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages)));
    } else {
      NvBf16CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const __nv_bfloat16* const a_cur = as_stage(cur);
    const std::uint8_t* const bc_cur = bc_stage(cur);
    const std::uint32_t* const bsc_cur = bsc_stage(cur);

    std::uint32_t sc_raw[kNt];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      sc_raw[nt] = bsc_cur[row_b_base + (static_cast<std::uint32_t>(nt) * 8U)];
    }

#pragma unroll
    for (int kk = 0; kk < kNvBf16BK; kk += 16) {
      const int sb_idx = kk >> 4;
      const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
      std::uint32_t af[2][4];
      NvBf16LdMatrix4(af[0], a_cur + (a_row_base * kNvBf16BK) + (s_c8 * 8U));
      const std::uint32_t boff = ((static_cast<std::uint32_t>(kk) >> 1U) + q) ^ b_swz;
      std::uint32_t b0[kNt];
      std::uint32_t b1[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t bidx =
            ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kNvBf16CodeStride) + boff;
        const std::uint32_t p0 = bc_cur[bidx];
        const std::uint32_t p1 = bc_cur[bidx + 4U];
        const std::uint32_t sb = (sc_raw[nt] >> (static_cast<std::uint32_t>(sb_idx) * 8U)) & 0xFFU;
        const float sb_f = NvBf16Ue4m3ToFloat(sb);
        b0[nt] = NvBf16DecodeE2m1Pair(p0, sb_f, rs[nt]);
        b1[nt] = NvBf16DecodeE2m1Pair(p1, sb_f, rs[nt]);
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          NvBf16LdMatrix4(
              af[(mt + 1) & 1],
              a_cur + ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kNvBf16BK) +
                  (s_c8 * 8U));
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          NvBf16Mma16816(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
        }
      }
    }
  }
  NvBf16CpAsyncWait<0>();

  auto store_pair = [&](std::uint32_t row, std::uint32_t col, float v0, float v1) {
    if (row >= a.rows || col >= a.outputs) return;
    if (a.y_bf16 != nullptr) {
      auto* const dst =
          static_cast<__nv_bfloat16*>(a.y_bf16) + (static_cast<std::uint64_t>(row) * a.y_stride) +
          col;
      if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U)) {
        *reinterpret_cast<std::uint32_t*>(dst) = NvBf16Pack2(v0, v1);
      } else {
        dst[0] = __float2bfloat16_rn(v0);
        if (col + 1U < a.outputs) dst[1] = __float2bfloat16_rn(v1);
      }
    } else {
      float* const dst = a.y + (static_cast<std::uint64_t>(row) * a.y_stride) + col;
      if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
      } else {
        dst[0] = v0;
        if (col + 1U < a.outputs) dst[1] = v1;
      }
    }
  };

  if constexpr (kGlu) {
#pragma unroll
    for (int nt = 0; nt < kNt / 2; ++nt) {
      const std::uint32_t col = n0 + (wn * static_cast<std::uint32_t>(kBN / 8)) +
                                (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                                 (static_cast<std::uint32_t>(mt) * 16U) + g;
        store_pair(r0, col,
                   Sm86Glu(a.glu, c[mt][nt][0], c[mt][nt + (kNt / 2)][0], a.limit),
                   Sm86Glu(a.glu, c[mt][nt][1], c[mt][nt + (kNt / 2)][1], a.limit));
        store_pair(r0 + 8U, col,
                   Sm86Glu(a.glu, c[mt][nt][2], c[mt][nt + (kNt / 2)][2], a.limit),
                   Sm86Glu(a.glu, c[mt][nt][3], c[mt][nt + (kNt / 2)][3], a.limit));
      }
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t col = n0 + (wn * static_cast<std::uint32_t>(kBN / 4)) +
                                (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                                 (static_cast<std::uint32_t>(mt) * 16U) + g;
        store_pair(r0, col, c[mt][nt][0], c[mt][nt][1]);
        store_pair(r0 + 8U, col, c[mt][nt][2], c[mt][nt][3]);
      }
    }
  }
#else
  (void)a;
  (void)l2_group;
#endif
}

template <int kBM, int kStages, bool kAtoms, bool kBf16In, bool kGlu = false>
bool LaunchNvfp4Bf16PipeInst(const Args& a, cudaStream_t s) {
  constexpr std::uint32_t kSmem = Nvfp4Bf16PipeSharedBytes<kBM, kNvBf16BN, kStages>();
  if (static_cast<std::uint64_t>(kSmem) > QueryBlockSharedBytes()) {
    return false;
  }
  static std::atomic<int> carveout[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) == cudaSuccess && device >= 0 && device < 16 &&
      carveout[device].load(std::memory_order_relaxed) == 0) {
    (void)cudaFuncSetAttribute(
        Nvfp4Bf16DensePipeKernel<kBM, kNvBf16BN, kStages, kAtoms, kBf16In, kGlu>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaGetLastError();
    carveout[device].store(1, std::memory_order_relaxed);
  }
  const dim3 grid(Blocks(a.outputs, static_cast<std::uint32_t>(kGlu ? (kNvBf16BN / 2) : kNvBf16BN)),
                  Blocks(a.rows, static_cast<std::uint32_t>(kBM)));
  const std::uint32_t l2_group =
      Nvfp4Bf16PipeL2Group(grid.y, static_cast<std::uint32_t>(kBM), a.w.k);
  Nvfp4Bf16DensePipeKernel<kBM, kNvBf16BN, kStages, kAtoms, kBf16In, kGlu>
      <<<grid, kNvBf16Threads, kSmem, s>>>(a, l2_group);
  return true;
}

template <bool kAtoms, bool kBf16In, bool kGlu = false>
std::optional<Status> LaunchNvfp4Bf16PipeKind(const Args& a, cudaStream_t s) {
  const std::uint32_t sms = static_cast<std::uint32_t>(std::max(QueryDeviceSms(), 1));
  const std::uint32_t tiles128 =
      Blocks(a.rows, static_cast<std::uint32_t>(kNvBf16BM)) *
      Blocks(a.outputs, static_cast<std::uint32_t>(kGlu ? (kNvBf16BN / 2) : kNvBf16BN));
  const char* const name =
      kGlu ? "llmp.decode.nvfp4_bf16_pipe_glu" : "llmp.decode.nvfp4_bf16_pipe";
  if (a.rows <= 256U || tiles128 < sms) {
    if (LaunchNvfp4Bf16PipeInst<kNvBf16BMSmall, 3, kAtoms, kBf16In, kGlu>(a, s) ||
        LaunchNvfp4Bf16PipeInst<kNvBf16BMSmall, 2, kAtoms, kBf16In, kGlu>(a, s)) {
      return Launched(name);
    }
  }
  if (LaunchNvfp4Bf16PipeInst<kNvBf16BM, 2, kAtoms, kBf16In, kGlu>(a, s)) {
    return Launched(name);
  }
  if (LaunchNvfp4Bf16PipeInst<kNvBf16BMSmall, 2, kAtoms, kBf16In, kGlu>(a, s)) {
    return Launched(name);
  }
  return std::nullopt;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void Fp8CpAsync16(void* to, const void* from) {
  const auto at = static_cast<std::uint32_t>(__cvta_generic_to_shared(to));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(at), "l"(from) : "memory");
}
__device__ __forceinline__ void Fp8CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" : : : "memory");
}
template <int kPending>
__device__ __forceinline__ void Fp8CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kPending) : "memory");
}

__device__ __forceinline__ void Fp8LdMatrix4(std::uint32_t (&r)[4], const void* p) {
  const auto at = static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(at));
}

[[maybe_unused]] inline constexpr std::uint32_t kE4m3EvenSignMask = (0x80U << 16U) | 0x80U;
[[maybe_unused]] inline constexpr std::uint32_t kE4m3EvenMagMask = (0x7FU << 16U) | 0x7FU;
[[maybe_unused]] inline constexpr std::uint32_t kE4m3OddMagMask = (0x7FU << 24U) | (0x7FU << 8U);
[[maybe_unused]] inline constexpr std::uint32_t kE4m3MagMask4 =
    (0x7FU << 24U) | (0x7FU << 16U) | (0x7FU << 8U) | 0x7FU;
[[maybe_unused]] inline constexpr std::uint32_t kByteOnes4 =
    (1U << 24U) | (1U << 16U) | (1U << 8U) | 1U;
[[maybe_unused]] inline constexpr std::uint32_t kByteSignMask4 =
    (0x80U << 24U) | (0x80U << 16U) | (0x80U << 8U) | 0x80U;
[[maybe_unused]] inline constexpr std::uint32_t kE4m3MagMask2 = (0x7FU << 8U) | 0x7FU;
[[maybe_unused]] inline constexpr std::uint32_t kByteOnes2 = (1U << 8U) | 1U;
[[maybe_unused]] inline constexpr std::uint32_t kByteSignMask2 = (0x80U << 8U) | 0x80U;

// Bit-exact E4M3FN -> FP16x2 -> F32 unpack for pre-Ada GPUs (no hardware
// cvt.rn.f16x2.e4m3x2): every finite E4M3FN byte b (including +/-0 and all
// 14 subnormals) is exactly 256.0 * f16(((b & 0x80) << 8) | ((b & 0x7F) << 7)).
// SWAR NaN check routes 0x7F/0xFF through precision::E4m3; unpacked once per
// word and shared across all Cols for exact F32 fmaf accumulation.
[[maybe_unused]] __device__ __forceinline__ void UnpackE4m3Word4(std::uint32_t w, float (&out)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  std::uint32_t h01_u = 0U;
  std::uint32_t h23_u = 0U;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h01_u) : "h"(static_cast<std::uint16_t>(w)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n"
      : "=r"(h23_u)
      : "h"(static_cast<std::uint16_t>(w >> 16U)));
  __half2 h01, h23;
  std::memcpy(&h01, &h01_u, sizeof(h01));
  std::memcpy(&h23, &h23_u, sizeof(h23));
  const float2 f01 = __half22float2(h01);
  const float2 f23 = __half22float2(h23);
  out[0] = f01.x;
  out[1] = f01.y;
  out[2] = f23.x;
  out[3] = f23.y;
#else
  if ((((w & kE4m3MagMask4) + kByteOnes4) & kByteSignMask4) != 0U) {
    constexpr float kInv256 = 0.00390625f;
    out[0] = E4m3(w & 0xFFU) * kInv256;
    out[1] = E4m3((w >> 8U) & 0xFFU) * kInv256;
    out[2] = E4m3((w >> 16U) & 0xFFU) * kInv256;
    out[3] = E4m3((w >> 24U) & 0xFFU) * kInv256;
    return;
  }
  const std::uint32_t u02 = ((w & kE4m3EvenSignMask) << 8U) | ((w & kE4m3EvenMagMask) << 7U);
  const std::uint32_t u13 = (w & kFp16x2SignMask) | ((w & kE4m3OddMagMask) >> 1U);
  __half2 h02, h13;
  std::memcpy(&h02, &u02, sizeof(h02));
  std::memcpy(&h13, &u13, sizeof(h13));
  const float2 f02 = __half22float2(h02);
  const float2 f13 = __half22float2(h13);
  out[0] = f02.x;
  out[1] = f13.x;
  out[2] = f02.y;
  out[3] = f13.y;
#endif
}

[[maybe_unused]] __device__ __forceinline__ std::uint32_t E4m3PairToF16Raw(std::uint32_t pair16) {
  const std::uint32_t lo = pair16 & 0xFFU;
  const std::uint32_t hi = (pair16 >> 8U) & 0xFFU;
  if ((((pair16 & kE4m3MagMask2) + kByteOnes2) & kByteSignMask2) != 0U) {
    constexpr std::uint32_t kFp16Nan = 0x7EU << 8U;
    const std::uint32_t h0 =
        ((lo & 0x7FU) == 0x7FU) ? kFp16Nan : (((lo & 0x80U) << 8U) | ((lo & 0x7FU) << 7U));
    const std::uint32_t h1 =
        ((hi & 0x7FU) == 0x7FU) ? kFp16Nan : (((hi & 0x80U) << 8U) | ((hi & 0x7FU) << 7U));
    return h0 | (h1 << 16U);
  }
  return ((lo & 0x80U) << 8U) | ((lo & 0x7FU) << 7U) | ((hi & 0x80U) << 24U) |
         ((hi & 0x7FU) << 23U);
}

[[maybe_unused]] __device__ __forceinline__ void E4m3QuadToF16Raw(std::uint32_t p0,
                                                                  std::uint32_t p1,
                                                                  std::uint32_t& b0,
                                                                  std::uint32_t& b1) {
  const std::uint32_t w = p0 | (p1 << 16U);
  if ((((w & kE4m3MagMask4) + kByteOnes4) & kByteSignMask4) == 0U) {
    constexpr std::uint32_t kExpandLoHi = PackNibbles4(0U, 4U, 1U, 4U);
    const std::uint32_t u0 = __byte_perm(p0, 0U, kExpandLoHi);
    const std::uint32_t u1 = __byte_perm(p1, 0U, kExpandLoHi);
    b0 = ((u0 & kE4m3EvenSignMask) << 8U) | ((u0 & kE4m3EvenMagMask) << 7U);
    b1 = ((u1 & kE4m3EvenSignMask) << 8U) | ((u1 & kE4m3EvenMagMask) << 7U);
    return;
  }
  b0 = E4m3PairToF16Raw(p0);
  b1 = E4m3PairToF16Raw(p1);
}

// Split FP32 weight scale into an exact power-of-two factor (pre-scaled by
// kE4m3ScaleFix for pre-Ada E4M3->FP16 decode) and a signed mantissa factor:
//   sc * scale_fix == pow2_fix * mant.
// Clamping p_exp to [-117, 119] guarantees every E4M3FN value in [2^-9, 448]
// multiplied by 2^p_exp stays a finite normal BF16 in [2^-126, 1.75 * 2^127]
// (zero weight rounding loss, zero overflow/subnormal flush), while folding any
// residual exponent into mant for FP32 application after accumulation.
__device__ __forceinline__ void SplitFp8Scale(float sc, float scale_fix, float& pow2_fix,
                                              float& mant) {
  if (sc == 0.0f) {
    pow2_fix = 0.0f;
    mant = 0.0f;
    return;
  }
  if (!isfinite(sc)) {
    pow2_fix = scale_fix;
    mant = sc;
    return;
  }
  int exp = 0;
  const float m = frexpf(sc, &exp);
  // frexpf returns |m| in [0.5, 1.0) with sc = m * 2^exp. Using raw_exp = exp - 1
  // gives 2^raw_exp <= |sc| < 2^(raw_exp + 1) and |2*m| in [1.0, 2.0), so the
  // pre-scaled weight never inflates above |w * sc| before accumulation.
  // BF16 normal exponents span [-126, 127]; E4M3FN non-zero magnitudes span
  // [2^-9, 1.75 * 2^8]. Keep e4m3 * 2^p_exp strictly inside normal BF16.
  constexpr int kBf16MaxExp = 127;
  constexpr int kMinSafeExp = -(kBf16MaxExp - 1) + 9;
  constexpr int kMaxSafeExp = kBf16MaxExp - 8;
  const int raw_exp = exp - 1;
  const int p_exp =
      raw_exp < kMinSafeExp ? kMinSafeExp : (raw_exp > kMaxSafeExp ? kMaxSafeExp : raw_exp);
  pow2_fix = ldexpf(scale_fix, p_exp);
  mant = ldexpf(m, exp - p_exp);
}

// Exact E4M3FN quad -> scaled packed BF16x2. On < sm_89, E4m3QuadToF16Raw emits
// e4m3 / 256, so callers pre-multiply `scale` by kE4m3ScaleFix (256.0f on
// < sm_89, 1.0f on >= sm_89) once per row/block outside the inner K loop.
__device__ __forceinline__ void E4m3QuadToBf16Scaled(std::uint32_t p0, std::uint32_t p1,
                                                     float scale, std::uint32_t& b0,
                                                     std::uint32_t& b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  std::uint32_t h0_u = 0U;
  std::uint32_t h1_u = 0U;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0_u) : "h"(static_cast<std::uint16_t>(p0)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1_u) : "h"(static_cast<std::uint16_t>(p1)));
#else
  std::uint32_t h0_u = 0U;
  std::uint32_t h1_u = 0U;
  E4m3QuadToF16Raw(p0, p1, h0_u, h1_u);
#endif
  __half2 h0, h1;
  std::memcpy(&h0, &h0_u, sizeof(h0));
  std::memcpy(&h1, &h1_u, sizeof(h1));
  const float2 f0 = __half22float2(h0);
  const float2 f1 = __half22float2(h1);
  b0 = NvBf16Pack2(f0.x * scale, f0.y * scale);
  b1 = NvBf16Pack2(f1.x * scale, f1.y * scale);
}
#endif

// Pre-Ada (sm_80..88) high-bandwidth GEMV (Regions=1) and fused Gate+Up GLU
// GEMV (Regions=2) for Fp8ScaledSplit (block128 and per-tensor): 16B coalesced
// uint4 loads (ld.global.cs for cold weights > 4 MiB), 2-stage register
// double-buffering, 5-op E4M3->FP16x2 unpack (folding 256.0 into the scale),
// and Regions * Outs weight rows per warp sharing F32 activation loads.
template <bool kPerTensor, int Cols, int Outs, int Warps, int Regions>
__global__ void __launch_bounds__(Warps * 32, (Cols >= 4 && Outs * Regions >= 4) ? 4 : 6)
    Fp8Sm86VectorKernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  static_assert(Warps == 2 || Warps == 4);
  static_assert(Outs == 1 || Outs == 2 || Outs == 4);
  static_assert(Regions == 1 || Regions == 2);

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t n0 =
      ((blockIdx.x * static_cast<std::uint32_t>(Warps)) + warp) * static_cast<std::uint32_t>(Outs);
  if (n0 >= a.outputs) return;

  const std::uint32_t segs = a.w.k / kSegment;
  const std::uint32_t per_projection = a.w.rows_per_scale;
  const std::uint32_t grid_cols = a.w.k >> 7U;
  const bool cold = (static_cast<std::uint64_t>(a.outputs) * a.w.k *
                     static_cast<std::uint64_t>(Regions)) > kSm86ColdWeightBytes;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  constexpr float kE4m3ScaleFix = 1.0f;
#else
  constexpr float kE4m3ScaleFix = 256.0f;
#endif

  // All Outs rows (n0..n0+Outs-1, aligned to Outs <= 4) share the same
  // 128-row scale block when a.first % Outs == 0 (enforced by launcher).
  const float* wscale_row0[Regions] = {};
  const std::uint8_t* wdata[Regions][Outs];
  float pt_pow2[Regions][Outs] = {};
#pragma unroll
  for (int reg = 0; reg < Regions; ++reg) {
    const Operand& op = (reg == 0) ? a.w : a.w2;
    const std::uint32_t first = (reg == 0) ? a.first : a.first2;
    if constexpr (!kPerTensor) {
      const std::uint32_t row0 = first + min(n0, a.outputs - 1U);
      wscale_row0[reg] = reinterpret_cast<const float*>(op.scales) +
                         (static_cast<std::uint64_t>(row0 >> 7U) * grid_cols);
    }
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint32_t r = first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
      wdata[reg][o] = op.data + (static_cast<std::uint64_t>(r) * op.k);
      if constexpr (kPerTensor) {
        const std::uint32_t proj = r < per_projection ? 0U : (r / per_projection);
        float unused_mant = 0.0f;
        SplitFp8Scale(__ldg(reinterpret_cast<const float*>(op.scales) + proj), kE4m3ScaleFix,
                      pt_pow2[reg][o], unused_mant);
      }
    }
  }

  float acc[Regions][Outs][Cols];
#pragma unroll
  for (int reg = 0; reg < Regions; ++reg)
#pragma unroll
    for (int o = 0; o < Outs; ++o)
#pragma unroll
      for (int t = 0; t < Cols; ++t) acc[reg][o][t] = 0.0f;

  const auto fetch_seg = [&](std::uint32_t seg, uint4 (&raw)[Regions][Outs], float (&sc)[Regions]) {
#pragma unroll
    for (int reg = 0; reg < Regions; ++reg) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const auto* const ptr = wdata[reg][o] + (static_cast<std::uint64_t>(seg) * kSegment);
        raw[reg][o] = cold ? Sm86LoadStream128(ptr) : __ldg(reinterpret_cast<const uint4*>(ptr));
      }
      if constexpr (!kPerTensor) {
        sc[reg] = __ldg(wscale_row0[reg] + ((seg * kSegment) >> 7U));
      }
    }
  };

  const auto consume_seg = [&](std::uint32_t seg, const uint4 (&raw)[Regions][Outs],
                               const float (&sc)[Regions]) {
    float pow2_fix[Regions] = {};
    float mant[Regions] = {};
    float seg_dot[Regions][Outs][Cols];
    if constexpr (!kPerTensor) {
#pragma unroll
      for (int reg = 0; reg < Regions; ++reg) {
        SplitFp8Scale(sc[reg], kE4m3ScaleFix, pow2_fix[reg], mant[reg]);
#pragma unroll
        for (int o = 0; o < Outs; ++o)
#pragma unroll
          for (int t = 0; t < Cols; ++t) seg_dot[reg][o][t] = 0.0f;
      }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float4 xv[Cols];
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const auto* xp = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
          xv[t] = __ldg(xp + q);
        }
      }
#pragma unroll
      for (int reg = 0; reg < Regions; ++reg) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint32_t word =
              q == 0 ? raw[reg][o].x
                     : (q == 1 ? raw[reg][o].y : (q == 2 ? raw[reg][o].z : raw[reg][o].w));
          float w4[4];
          UnpackE4m3Word4(word, w4);
          float p2 = 0.0f;
          if constexpr (kPerTensor) {
            p2 = pt_pow2[reg][o];
          } else {
            p2 = pow2_fix[reg];
          }
          w4[0] *= p2;
          w4[1] *= p2;
          w4[2] *= p2;
          w4[3] *= p2;
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              if constexpr (kPerTensor) {
                float s = acc[reg][o][t];
                s = fmaf(w4[0], xv[t].x, s);
                s = fmaf(w4[1], xv[t].y, s);
                s = fmaf(w4[2], xv[t].z, s);
                s = fmaf(w4[3], xv[t].w, s);
                acc[reg][o][t] = s;
              } else {
                float s = seg_dot[reg][o][t];
                s = fmaf(w4[0], xv[t].x, s);
                s = fmaf(w4[1], xv[t].y, s);
                s = fmaf(w4[2], xv[t].z, s);
                s = fmaf(w4[3], xv[t].w, s);
                seg_dot[reg][o][t] = s;
              }
            }
          }
        }
      }
    }
    if constexpr (!kPerTensor) {
#pragma unroll
      for (int reg = 0; reg < Regions; ++reg) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              acc[reg][o][t] = fmaf(seg_dot[reg][o][t], mant[reg], acc[reg][o][t]);
            }
          }
        }
      }
    }
  };

  if (lane < segs) {
    uint4 cur_raw[Regions][Outs];
    float cur_sc[Regions] = {};
    fetch_seg(lane, cur_raw, cur_sc);
    for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
      uint4 nxt_raw[Regions][Outs];
      float nxt_sc[Regions] = {};
      const std::uint32_t seg_nxt = seg + 32U;
      if (seg_nxt < segs) {
        fetch_seg(seg_nxt, nxt_raw, nxt_sc);
      }
      consume_seg(seg, cur_raw, cur_sc);
      if (seg_nxt < segs) {
#pragma unroll
        for (int reg = 0; reg < Regions; ++reg) {
#pragma unroll
          for (int o = 0; o < Outs; ++o) cur_raw[reg][o] = nxt_raw[reg][o];
          cur_sc[reg] = nxt_sc[reg];
        }
      }
    }
  }

#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    if (n >= a.outputs) continue;
    const std::uint32_t r0 = a.first + n;
    float rscale0 = RowScale(a.w, r0);
    if constexpr (kPerTensor) {
      const std::uint32_t proj = r0 < per_projection ? 0U : (r0 / per_projection);
      float unused_pow2 = 0.0f;
      float mant0 = 1.0f;
      SplitFp8Scale(__ldg(reinterpret_cast<const float*>(a.w.scales) + proj), kE4m3ScaleFix,
                    unused_pow2, mant0);
      rscale0 *= mant0;
    }
    float rscale1 = 1.0f;
    if constexpr (Regions == 2) {
      const std::uint32_t r1 = a.first2 + n;
      rscale1 = RowScale(a.w2, r1);
      if constexpr (kPerTensor) {
        const std::uint32_t proj = r1 < per_projection ? 0U : (r1 / per_projection);
        float unused_pow2 = 0.0f;
        float mant1 = 1.0f;
        SplitFp8Scale(__ldg(reinterpret_cast<const float*>(a.w2.scales) + proj), kE4m3ScaleFix,
                      unused_pow2, mant1);
        rscale1 *= mant1;
      }
    }
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s0 = WarpSum(acc[0][o][t]);
        if constexpr (Regions == 2) {
          const float s1 = WarpSum(acc[1][o][t]);
          if (lane == 0U) {
            const float g = __fmul_rn(s0, rscale0);
            const float u = __fmul_rn(s1, rscale1);
            a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = Sm86Glu(a.glu, g, u, a.limit);
          }
        } else {
          if (lane == 0U) {
            float out = __fmul_rn(s0, rscale0);
            if (a.c != nullptr) {
              out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n]);
            }
            if (a.relu2) {
              out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
            }
            a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = out;
          }
        }
      }
    }
  }
#else
  (void)a;
#endif
}

template <bool kPerTensor, int Cols, int Outs, int Warps, int Regions>
Status LaunchFp8Sm86VecInst(const Args& a, cudaStream_t s) {
  const dim3 grid(Blocks(a.outputs, static_cast<std::uint32_t>(Warps * Outs)));
  Fp8Sm86VectorKernel<kPerTensor, Cols, Outs, Warps, Regions><<<grid, Warps * 32, 0, s>>>(a);
  return Launched(Regions == 2 ? "llmp.decode.vector_glu"
                               : (Outs == 1 ? "llmp.decode.vector" : "llmp.decode.vector_outs"));
}

// Pre-Ada (sm_80..88) 128x128x64 3-stage cp.async Tensor-Core GEMM for
// Fp8ScaledSplit (block128 and per-tensor).
inline constexpr int kFp8PipeBM = 128;
inline constexpr int kFp8PipeBMSmall = 64;
inline constexpr int kFp8PipeBN = 128;
inline constexpr int kFp8PipeBK = 64;
inline constexpr int kFp8PipeThreads = 256;

template <int kBM, int kStages>
constexpr std::uint32_t Fp8DensePipeSharedBytes() {
  static_assert(kStages == 2);
  return static_cast<std::uint32_t>((kStages * kBM * kFp8PipeBK * sizeof(__nv_bfloat16)) +
                                    (kStages * kFp8PipeBN * kFp8PipeBK) +
                                    (kStages * kFp8PipeBN * sizeof(float)));
}

std::uint32_t Fp8DensePipeL2Group(int device, std::uint32_t grid_m, std::uint32_t bm,
                                  std::uint32_t k) {
  static std::atomic<std::uint64_t> l2_cache[16] = {};
  std::uint64_t l2_bytes = 0;
  if (device >= 0) {
    std::uint64_t cached = device < 16 ? l2_cache[device].load(std::memory_order_relaxed) : 0U;
    if (cached == 0U) {
      int l2 = 0;
      if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) != cudaSuccess || l2 < 0) {
        l2 = 0;
        (void)cudaGetLastError();
      }
      cached = static_cast<std::uint64_t>(l2) + 1U;
      if (device < 16) l2_cache[device].store(cached, std::memory_order_relaxed);
    }
    l2_bytes = cached - 1U;
  }
  const std::uint64_t budget = l2_bytes > 0U ? (l2_bytes * 2U) / 3U : (16ULL << 20U);
  const std::uint64_t tile_bytes = static_cast<std::uint64_t>(bm) * k * 2U;
  const std::uint32_t from_l2 =
      tile_bytes > 0U
          ? static_cast<std::uint32_t>(std::min<std::uint64_t>(grid_m, budget / tile_bytes))
          : grid_m;
  return std::max(std::min(grid_m, 4U), from_l2);
}

template <int kBM, int kStages, bool kPerTensor>
__global__ void __launch_bounds__(kFp8PipeThreads, kBM == 64 ? 2 : 1)
    Fp8Sm86DensePipeKernel(const Args a, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  static_assert(kStages == 2);
  constexpr int kMt = (kBM / 2) / 16;         // 2 (BM=64) or 4 (BM=128)
  constexpr int kNt = (kFp8PipeBN / 4) / 8;   // 4
  constexpr int kARows = kBM / 16;
  extern __shared__ __align__(16) std::uint8_t dense_smem[];
  auto* const as_base = reinterpret_cast<__nv_bfloat16*>(dense_smem);
  std::uint8_t* const b_codes_base =
      dense_smem + (kStages * kBM * kFp8PipeBK * sizeof(__nv_bfloat16));
  auto* const b_scales_base =
      reinterpret_cast<float*>(b_codes_base + (kStages * kFp8PipeBN * kFp8PipeBK));

  const auto as_stage = [&](int stage) -> __nv_bfloat16* {
    return as_base + (stage * kBM * kFp8PipeBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return b_codes_base + (stage * kFp8PipeBN * kFp8PipeBK);
  };
  const auto sc_stage = [&](int stage) -> float* {
    return b_scales_base + (stage * kFp8PipeBN);
  };

  const Operand& w = a.w;
  const std::uint32_t grid_n = gridDim.x;
  const std::uint32_t grid_m = gridDim.y;
  const std::uint32_t linear = (blockIdx.y * grid_n) + blockIdx.x;
  const std::uint32_t tiles_per_group = l2_group * grid_n;
  const std::uint32_t group_id = linear / tiles_per_group;
  const std::uint32_t first_m = group_id * l2_group;
  const std::uint32_t group_m = min(grid_m - first_m, l2_group);
  const std::uint32_t in_group = linear % tiles_per_group;
  const std::uint32_t tile_m = first_m + (in_group % group_m);
  const std::uint32_t tile_n = in_group / group_m;

  const std::uint32_t m0 = tile_m * static_cast<std::uint32_t>(kBM);
  const std::uint32_t n0 = tile_n * static_cast<std::uint32_t>(kFp8PipeBN);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;
  const std::uint32_t wn = warp_id & 3U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t steps = w.k / kFp8PipeBK;
  const std::uint32_t per_projection = w.rows_per_scale;
  const std::uint32_t grid_cols = w.k >> 7U;

  const std::uint32_t br0 = tid >> 2U;
  const std::uint32_t col16 = tid & 3U;
  const std::uint32_t arow0 = tid >> 4U;
  const std::uint32_t acol8 = (tid & 15U) >> 1U;
  const std::uint32_t acol_f32 = (tid & 15U) * 4U;
  const std::uint32_t sub4 = (tid & 1U) * 4U;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  constexpr float kE4m3ScaleFix = 1.0f;
#else
  constexpr float kE4m3ScaleFix = 256.0f;
#endif
  const std::uint32_t row_b_base = (wn * 32U) + g;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_c8 = lane >> 4U;
  const std::uint32_t lane_r7 = lane & 7U;

  auto issue_b = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kFp8PipeBK;
    std::uint8_t* const bc = bc_stage(stage);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const std::uint32_t r = br0 + (static_cast<std::uint32_t>(i) * 64U);
      const std::uint32_t swz_c16 = col16 ^ (r & 3U);
      std::uint8_t* const b_dst = bc + (r * kFp8PipeBK) + (swz_c16 * 16U);
      const std::uint32_t bn = n0 + r;
      if (bn < a.outputs) {
        const std::uint32_t b_row = a.first + bn;
        const std::uint8_t* const b_src =
            w.data + (static_cast<std::uint64_t>(b_row) * w.k) + k0 + (col16 * 16U);
        Fp8CpAsync16(b_dst, b_src);
      } else {
        *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
      }
    }
    Fp8CpAsyncCommit();
    if constexpr (!kPerTensor) {
      if (tid < static_cast<std::uint32_t>(kFp8PipeBN)) {
        float sc = 0.0f;
        const std::uint32_t bn = n0 + tid;
        if (bn < a.outputs) {
          const std::uint32_t b_row = a.first + bn;
          const float b_sc = __ldg(reinterpret_cast<const float*>(w.scales) +
                                   (static_cast<std::uint64_t>(b_row >> 7U) * grid_cols) +
                                   (k0 >> 7U));
          sc = b_sc * RowScale(w, b_row);
        }
        sc_stage(stage)[tid] = sc;
      }
    }
  };

  auto fetch_a = [&](std::uint32_t st, float4 (&v)[kARows]) {
    const std::uint32_t k0 = st * kFp8PipeBK;
#pragma unroll
    for (int i = 0; i < kARows; ++i) {
      const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 16U);
      if (m0 + r < a.rows) {
        v[i] = __ldg(reinterpret_cast<const float4*>(
            a.x + (static_cast<std::uint64_t>(m0 + r) * a.x_stride) + k0 + acol_f32));
      } else {
        v[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
  };

  // Pack F32 A directly into BF16 SMEM (full BF16 range, zero rescaling).
  auto store_a = [&](int stage, float4 (&v)[kARows]) {
    __nv_bfloat16* const a_stage = as_stage(stage);
#pragma unroll
    for (int i = 0; i < kARows; ++i) {
      const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 16U);
      const std::uint32_t s_c8 = acol8 ^ (r & 7U);
      __nv_bfloat16* const a_dst = a_stage + (r * kFp8PipeBK) + (s_c8 * 8U) + sub4;
      if (m0 + r < a.rows) {
        *reinterpret_cast<uint2*>(a_dst) =
            make_uint2(NvBf16Pack2(v[i].x, v[i].y), NvBf16Pack2(v[i].z, v[i].w));
      } else {
        *reinterpret_cast<uint2*>(a_dst) = make_uint2(0U, 0U);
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

  float blk[kPerTensor ? 1 : kMt][kPerTensor ? 1 : kNt][4];
  if constexpr (!kPerTensor) {
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
        for (int l = 0; l < 4; ++l) blk[mt][nt][l] = 0.0f;
  }

  float w_pow2[kNt];
  if constexpr (kPerTensor) {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t bn = n0 + row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
      float sc = 0.0f;
      if (bn < a.outputs) {
        const std::uint32_t b_row = a.first + bn;
        const std::uint32_t proj = b_row < per_projection ? 0U : (b_row / per_projection);
        sc = __ldg(reinterpret_cast<const float*>(w.scales) + proj) * RowScale(w, b_row);
      }
      float unused_mant = 0.0f;
      SplitFp8Scale(sc, kE4m3ScaleFix, w_pow2[nt], unused_mant);
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) w_pow2[nt] = 0.0f;
  }

  if (steps > 0U) {
    issue_b(0U, 0);
    float4 v0[kARows];
    fetch_a(0U, v0);
    store_a(0, v0);
  }

  for (std::uint32_t st = 0; st < steps; ++st) {
    Fp8CpAsyncWait<0>();
    __syncthreads();
    const std::uint32_t nxt_st = st + 1U;
    float4 v_nxt[kARows];
    if (nxt_st < steps) {
      issue_b(nxt_st, static_cast<int>(nxt_st & 1U));
      fetch_a(nxt_st, v_nxt);
    }

    const int cur = static_cast<int>(st & 1U);
    const __nv_bfloat16* const a_cur = as_stage(cur);
    const std::uint8_t* const bc_cur = bc_stage(cur);
    if constexpr (!kPerTensor) {
      if ((st & 1U) == 0U) {
        const float* const sc_cur = sc_stage(cur);
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          float unused_mant = 0.0f;
          SplitFp8Scale(sc_cur[row_b_base + (static_cast<std::uint32_t>(nt) * 8U)], kE4m3ScaleFix,
                        w_pow2[nt], unused_mant);
        }
      }
    }

#pragma unroll
    for (int kk = 0; kk < kFp8PipeBK; kk += 16) {
      const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
      std::uint32_t af[2][4];
      Fp8LdMatrix4(af[0], a_cur + (a_row_base * kFp8PipeBK) + (s_c8 * 8U));
      const std::uint32_t c16 = static_cast<std::uint32_t>(kk) >> 4U;
      std::uint32_t b0[kNt];
      std::uint32_t b1[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t rb = row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
        const std::uint32_t swz_c16 = c16 ^ (rb & 3U);
        const std::uint8_t* const bp = bc_cur + (rb * kFp8PipeBK) + (swz_c16 * 16U) + (q * 2U);
        const std::uint32_t p0 = *reinterpret_cast<const std::uint16_t*>(bp);
        const std::uint32_t p1 = *reinterpret_cast<const std::uint16_t*>(bp + 8U);
        E4m3QuadToBf16Scaled(p0, p1, w_pow2[nt], b0[nt], b1[nt]);
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          Fp8LdMatrix4(af[(mt + 1) & 1],
                       a_cur +
                           ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kFp8PipeBK) +
                           (s_c8 * 8U));
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          if constexpr (kPerTensor) {
            NvBf16Mma16816(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
          } else {
            NvBf16Mma16816(blk[mt][nt], af[mt & 1], b0[nt], b1[nt]);
          }
        }
      }
    }

    if constexpr (!kPerTensor) {
      if (((st & 1U) == 1U) || (st + 1U == steps)) {
        const float* const sc_cur = sc_stage(cur);
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const std::uint32_t c_loc = (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
          const float2 bsc = *reinterpret_cast<const float2*>(sc_cur + c_loc);
          float unused_p0 = 0.0f, unused_p1 = 0.0f, m0_s = 0.0f, m1_s = 0.0f;
          SplitFp8Scale(bsc.x, kE4m3ScaleFix, unused_p0, m0_s);
          SplitFp8Scale(bsc.y, kE4m3ScaleFix, unused_p1, m1_s);
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            c[mt][nt][0] = fmaf(blk[mt][nt][0], m0_s, c[mt][nt][0]);
            c[mt][nt][1] = fmaf(blk[mt][nt][1], m1_s, c[mt][nt][1]);
            c[mt][nt][2] = fmaf(blk[mt][nt][2], m0_s, c[mt][nt][2]);
            c[mt][nt][3] = fmaf(blk[mt][nt][3], m1_s, c[mt][nt][3]);
            blk[mt][nt][0] = 0.0f;
            blk[mt][nt][1] = 0.0f;
            blk[mt][nt][2] = 0.0f;
            blk[mt][nt][3] = 0.0f;
          }
        }
      }
    }

    if (nxt_st < steps) {
      store_a(static_cast<int>(nxt_st & 1U), v_nxt);
    }
  }

  auto store_pair = [&](std::uint32_t row_out, std::uint32_t col, float v0, float v1) {
    if (row_out >= a.rows || col >= a.outputs) return;
    float* const dst = a.y + (static_cast<std::uint64_t>(row_out) * a.y_stride) + col;
    if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
      *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
    } else {
      dst[0] = v0;
      if (col + 1U < a.outputs) dst[1] = v1;
    }
  };

#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const std::uint32_t col = n0 + (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
    float s0 = 1.0f;
    float s1 = 1.0f;
    if constexpr (kPerTensor) {
      if (col < a.outputs) {
        const std::uint32_t r = a.first + col;
        const std::uint32_t proj = r < per_projection ? 0U : (r / per_projection);
        float unused_p = 0.0f;
        SplitFp8Scale(__ldg(reinterpret_cast<const float*>(w.scales) + proj) * RowScale(w, r),
                      kE4m3ScaleFix, unused_p, s0);
      }
      if (col + 1U < a.outputs) {
        const std::uint32_t r = a.first + col + 1U;
        const std::uint32_t proj = r < per_projection ? 0U : (r / per_projection);
        float unused_p = 0.0f;
        SplitFp8Scale(__ldg(reinterpret_cast<const float*>(w.scales) + proj) * RowScale(w, r),
                      kE4m3ScaleFix, unused_p, s1);
      }
    }
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                               (static_cast<std::uint32_t>(mt) * 16U) + g;
      if constexpr (kPerTensor) {
        store_pair(r0, col, c[mt][nt][0] * s0, c[mt][nt][1] * s1);
        store_pair(r0 + 8U, col, c[mt][nt][2] * s0, c[mt][nt][3] * s1);
      } else {
        store_pair(r0, col, c[mt][nt][0], c[mt][nt][1]);
        store_pair(r0 + 8U, col, c[mt][nt][2], c[mt][nt][3]);
      }
    }
  }
#else
  (void)a;
  (void)l2_group;
#endif
}

template <int kBM, int kStages, bool kPerTensor>
bool LaunchFp8Sm86PipeInst(const Args& a, cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = Fp8DensePipeSharedBytes<kBM, kStages>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(Fp8Sm86DensePipeKernel<kBM, kStages, kPerTensor>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (!ok) (void)cudaGetLastError();
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
  }
  if (!ok) return false;
  const dim3 grid(Blocks(a.outputs, kFp8PipeBN), Blocks(a.rows, static_cast<std::uint32_t>(kBM)));
  const std::uint32_t l2_group = Fp8DensePipeL2Group(device, grid.y, static_cast<std::uint32_t>(kBM), a.w.k);
  Fp8Sm86DensePipeKernel<kBM, kStages, kPerTensor><<<grid, kFp8PipeThreads, kSmem, s>>>(a, l2_group);
  return true;
}

// Pre-convert F32 activations (rows x K) into contiguous BF16 (full BF16 dynamic
// range, zero rescaling). 16 threads per 64-element block, 16 blocks per 256-thread CTA.
__global__ void __launch_bounds__(256)
    ConvertFp8Sm86Bf16InputKernel(const float* __restrict__ x, std::uint64_t x_stride,
                                  std::uint32_t rows, std::uint32_t k,
                                  __nv_bfloat16* __restrict__ a_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const std::uint32_t steps = k >> 6U;
  const std::uint64_t total_blocks = static_cast<std::uint64_t>(rows) * steps;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t local_blk = tid >> 4U;
  const std::uint32_t sub = tid & 15U;

  for (std::uint64_t gblk = (static_cast<std::uint64_t>(blockIdx.x) * 16U) + local_blk;
       gblk < total_blocks; gblk += static_cast<std::uint64_t>(gridDim.x) * 16U) {
    const auto row = static_cast<std::uint32_t>(gblk / steps);
    const auto st = static_cast<std::uint32_t>(gblk % steps);
    const std::uint32_t col = (st << 6U) + (sub << 2U);
    const float4 v = __ldg(reinterpret_cast<const float4*>(
        x + (static_cast<std::uint64_t>(row) * x_stride) + col));
    auto* const dst =
        reinterpret_cast<uint2*>(a_bf16 + (static_cast<std::uint64_t>(row) * k) + col);
    *dst = make_uint2(NvBf16Pack2(v.x, v.y), NvBf16Pack2(v.z, v.w));
  }
#else
  (void)x;
  (void)x_stride;
  (void)rows;
  (void)k;
  (void)a_bf16;
#endif
}

template <int kBM, int kStages>
constexpr std::uint32_t Fp8DensePipePreconvSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kFp8PipeBK * sizeof(__nv_bfloat16)) +
                                    (kStages * kFp8PipeBN * kFp8PipeBK) +
                                    (kStages * kFp8PipeBN * sizeof(float)));
}

// Multi-stage cp.async BF16 Tensor-Core GEMM over BF16 activations (DequantGemm
// path for Fp8ScaledSplit on kBf16Mma GPUs). Preserves full BF16 activation range
// with F32 accumulation (m16n8k16.row.col.f32.bf16.bf16.f32) and zero rescaling.
template <int kBM, int kStages, bool kPerTensor>
__global__ void __launch_bounds__(kFp8PipeThreads, kBM == 64 ? 2 : 1)
    Fp8Sm86DensePipePreconvKernel(const Args a, const __nv_bfloat16* __restrict__ a_bf16,
                                  const std::uint64_t a_stride, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kMt = (kBM / 2) / 16;
  constexpr int kNt = (kFp8PipeBN / 4) / 8;
  extern __shared__ __align__(16) std::uint8_t dense_smem[];
  auto* const as_base = reinterpret_cast<__nv_bfloat16*>(dense_smem);
  std::uint8_t* const b_codes_base =
      dense_smem + (kStages * kBM * kFp8PipeBK * sizeof(__nv_bfloat16));
  auto* const b_scales_base =
      reinterpret_cast<float*>(b_codes_base + (kStages * kFp8PipeBN * kFp8PipeBK));

  const auto as_stage = [&](int stage) -> __nv_bfloat16* {
    return as_base + (stage * kBM * kFp8PipeBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return b_codes_base + (stage * kFp8PipeBN * kFp8PipeBK);
  };
  const auto sc_stage = [&](int stage) -> float* {
    return b_scales_base + (stage * kFp8PipeBN);
  };

  const Operand& w = a.w;
  const std::uint32_t grid_n = gridDim.x;
  const std::uint32_t grid_m = gridDim.y;
  const std::uint32_t linear = (blockIdx.y * grid_n) + blockIdx.x;
  const std::uint32_t tiles_per_group = l2_group * grid_n;
  const std::uint32_t group_id = linear / tiles_per_group;
  const std::uint32_t first_m = group_id * l2_group;
  const std::uint32_t group_m = min(grid_m - first_m, l2_group);
  const std::uint32_t in_group = linear % tiles_per_group;
  const std::uint32_t tile_m = first_m + (in_group % group_m);
  const std::uint32_t tile_n = in_group / group_m;

  const std::uint32_t m0 = tile_m * static_cast<std::uint32_t>(kBM);
  const std::uint32_t n0 = tile_n * static_cast<std::uint32_t>(kFp8PipeBN);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;
  const std::uint32_t wn = warp_id & 3U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t steps = w.k / kFp8PipeBK;
  const std::uint32_t per_projection = w.rows_per_scale;
  const std::uint32_t grid_cols = w.k >> 7U;

  const std::uint32_t br0 = tid >> 2U;
  const std::uint32_t col16 = tid & 3U;
  const std::uint32_t arow0 = tid >> 3U;  // 0..31 (8 bf16s = 16B per thread)
  const std::uint32_t acol8 = tid & 7U;   // 0..7
  const bool a_full = (m0 + static_cast<std::uint32_t>(kBM)) <= a.rows;
  const __nv_bfloat16* const a_bf16_base =
      a_bf16 + (static_cast<std::uint64_t>(m0 + arow0) * a_stride) + (acol8 * 8U);
  const std::uint64_t a_stride32 = static_cast<std::uint64_t>(32U) * a_stride;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  constexpr float kE4m3ScaleFix = 1.0f;
#else
  constexpr float kE4m3ScaleFix = 256.0f;
#endif
  const std::uint32_t row_b_base = (wn * 32U) + g;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_c8 = lane >> 4U;
  const std::uint32_t lane_r7 = lane & 7U;

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kFp8PipeBK;
    std::uint8_t* const bc = bc_stage(stage);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const std::uint32_t r = br0 + (static_cast<std::uint32_t>(i) * 64U);
      const std::uint32_t swz_c16 = col16 ^ (r & 3U);
      std::uint8_t* const b_dst = bc + (r * kFp8PipeBK) + (swz_c16 * 16U);
      const std::uint32_t bn = n0 + r;
      if (bn < a.outputs) {
        const std::uint32_t b_row = a.first + bn;
        const std::uint8_t* const b_src =
            w.data + (static_cast<std::uint64_t>(b_row) * w.k) + k0 + (col16 * 16U);
        Fp8CpAsync16(b_dst, b_src);
      } else {
        *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
      }
    }
    __nv_bfloat16* const a_stage = as_stage(stage);
    constexpr int kARows = kBM / 32;
    const __nv_bfloat16* a_src = a_bf16_base + k0;
    if (a_full) {
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
        const std::uint32_t s_c8 = acol8 ^ (r & 7U);
        Fp8CpAsync16(a_stage + (r * kFp8PipeBK) + (s_c8 * 8U), a_src);
        a_src += a_stride32;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
        const std::uint32_t s_c8 = acol8 ^ (r & 7U);
        __nv_bfloat16* const a_dst = a_stage + (r * kFp8PipeBK) + (s_c8 * 8U);
        if (m0 + r < a.rows) {
          Fp8CpAsync16(a_dst, a_src);
        } else {
          *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
        }
        a_src += a_stride32;
      }
    }
    Fp8CpAsyncCommit();
    if constexpr (!kPerTensor) {
      if (tid < static_cast<std::uint32_t>(kFp8PipeBN)) {
        float sc = 0.0f;
        const std::uint32_t bn = n0 + tid;
        if (bn < a.outputs) {
          const std::uint32_t b_row = a.first + bn;
          const float b_sc = __ldg(reinterpret_cast<const float*>(w.scales) +
                                   (static_cast<std::uint64_t>(b_row >> 7U) * grid_cols) +
                                   (k0 >> 7U));
          sc = b_sc * RowScale(w, b_row);
        }
        sc_stage(stage)[tid] = sc;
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

  float blk[kPerTensor ? 1 : kMt][kPerTensor ? 1 : kNt][4];
  if constexpr (!kPerTensor) {
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
        for (int l = 0; l < 4; ++l) blk[mt][nt][l] = 0.0f;
  }

  float w_pow2[kNt];
  if constexpr (kPerTensor) {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t bn = n0 + row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
      float sc = 0.0f;
      if (bn < a.outputs) {
        const std::uint32_t b_row = a.first + bn;
        const std::uint32_t proj = b_row < per_projection ? 0U : (b_row / per_projection);
        sc = __ldg(reinterpret_cast<const float*>(w.scales) + proj) * RowScale(w, b_row);
      }
      float unused_mant = 0.0f;
      SplitFp8Scale(sc, kE4m3ScaleFix, w_pow2[nt], unused_mant);
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) w_pow2[nt] = 0.0f;
  }

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_loads(static_cast<std::uint32_t>(s), s);
    } else {
      Fp8CpAsyncCommit();
    }
  }

  for (std::uint32_t st = 0; st < steps; ++st) {
    Fp8CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    if (nxt_st < steps) {
      issue_loads(nxt_st, static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages)));
    } else {
      Fp8CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const __nv_bfloat16* const a_cur = as_stage(cur);
    const std::uint8_t* const bc_cur = bc_stage(cur);
    if constexpr (!kPerTensor) {
      if ((st & 1U) == 0U) {
        const float* const sc_cur = sc_stage(cur);
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          float unused_mant = 0.0f;
          SplitFp8Scale(sc_cur[row_b_base + (static_cast<std::uint32_t>(nt) * 8U)], kE4m3ScaleFix,
                        w_pow2[nt], unused_mant);
        }
      }
    }

#pragma unroll
    for (int kk = 0; kk < kFp8PipeBK; kk += 16) {
      const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
      std::uint32_t af[2][4];
      Fp8LdMatrix4(af[0], a_cur + (a_row_base * kFp8PipeBK) + (s_c8 * 8U));
      const std::uint32_t c16 = static_cast<std::uint32_t>(kk) >> 4U;
      std::uint32_t b0[kNt];
      std::uint32_t b1[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t rb = row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
        const std::uint32_t swz_c16 = c16 ^ (rb & 3U);
        const std::uint8_t* const bp = bc_cur + (rb * kFp8PipeBK) + (swz_c16 * 16U) + (q * 2U);
        const std::uint32_t p0 = *reinterpret_cast<const std::uint16_t*>(bp);
        const std::uint32_t p1 = *reinterpret_cast<const std::uint16_t*>(bp + 8U);
        E4m3QuadToBf16Scaled(p0, p1, w_pow2[nt], b0[nt], b1[nt]);
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          Fp8LdMatrix4(af[(mt + 1) & 1],
                       a_cur +
                           ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kFp8PipeBK) +
                           (s_c8 * 8U));
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          if constexpr (kPerTensor) {
            NvBf16Mma16816(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
          } else {
            NvBf16Mma16816(blk[mt][nt], af[mt & 1], b0[nt], b1[nt]);
          }
        }
      }
    }

    if constexpr (!kPerTensor) {
      if (((st & 1U) == 1U) || (st + 1U == steps)) {
        const float* const sc_cur = sc_stage(cur);
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const std::uint32_t c_loc = (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
          const float2 bsc = *reinterpret_cast<const float2*>(sc_cur + c_loc);
          float unused_p0 = 0.0f, unused_p1 = 0.0f, m0_s = 0.0f, m1_s = 0.0f;
          SplitFp8Scale(bsc.x, kE4m3ScaleFix, unused_p0, m0_s);
          SplitFp8Scale(bsc.y, kE4m3ScaleFix, unused_p1, m1_s);
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            c[mt][nt][0] = fmaf(blk[mt][nt][0], m0_s, c[mt][nt][0]);
            c[mt][nt][1] = fmaf(blk[mt][nt][1], m1_s, c[mt][nt][1]);
            c[mt][nt][2] = fmaf(blk[mt][nt][2], m0_s, c[mt][nt][2]);
            c[mt][nt][3] = fmaf(blk[mt][nt][3], m1_s, c[mt][nt][3]);
            blk[mt][nt][0] = 0.0f;
            blk[mt][nt][1] = 0.0f;
            blk[mt][nt][2] = 0.0f;
            blk[mt][nt][3] = 0.0f;
          }
        }
      }
    }
  }
  Fp8CpAsyncWait<0>();

  auto store_pair = [&](std::uint32_t row_out, std::uint32_t col, float v0, float v1) {
    if (row_out >= a.rows || col >= a.outputs) return;
    float* const dst = a.y + (static_cast<std::uint64_t>(row_out) * a.y_stride) + col;
    if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
      *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
    } else {
      dst[0] = v0;
      if (col + 1U < a.outputs) dst[1] = v1;
    }
  };

#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const std::uint32_t col = n0 + (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
    float s0 = 1.0f;
    float s1 = 1.0f;
    if constexpr (kPerTensor) {
      if (col < a.outputs) {
        const std::uint32_t r = a.first + col;
        const std::uint32_t proj = r < per_projection ? 0U : (r / per_projection);
        float unused_p = 0.0f;
        SplitFp8Scale(__ldg(reinterpret_cast<const float*>(w.scales) + proj) * RowScale(w, r),
                      kE4m3ScaleFix, unused_p, s0);
      }
      if (col + 1U < a.outputs) {
        const std::uint32_t r = a.first + col + 1U;
        const std::uint32_t proj = r < per_projection ? 0U : (r / per_projection);
        float unused_p = 0.0f;
        SplitFp8Scale(__ldg(reinterpret_cast<const float*>(w.scales) + proj) * RowScale(w, r),
                      kE4m3ScaleFix, unused_p, s1);
      }
    }
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                               (static_cast<std::uint32_t>(mt) * 16U) + g;
      if constexpr (kPerTensor) {
        store_pair(r0, col, c[mt][nt][0] * s0, c[mt][nt][1] * s1);
        store_pair(r0 + 8U, col, c[mt][nt][2] * s0, c[mt][nt][3] * s1);
      } else {
        store_pair(r0, col, c[mt][nt][0], c[mt][nt][1]);
        store_pair(r0 + 8U, col, c[mt][nt][2], c[mt][nt][3]);
      }
    }
  }
#else
  (void)a;
  (void)a_bf16;
  (void)a_stride;
  (void)l2_group;
#endif
}

template <int kBM, int kStages, bool kPerTensor>
bool LaunchFp8Sm86PreconvInst(const Args& a, const __nv_bfloat16* a_bf16, std::uint64_t a_stride,
                              cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = Fp8DensePipePreconvSharedBytes<kBM, kStages>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(Fp8Sm86DensePipePreconvKernel<kBM, kStages, kPerTensor>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (!ok) (void)cudaGetLastError();
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
  }
  if (!ok) return false;
  const dim3 grid(Blocks(a.outputs, kFp8PipeBN), Blocks(a.rows, static_cast<std::uint32_t>(kBM)));
  const std::uint32_t l2_group =
      Fp8DensePipeL2Group(device, grid.y, static_cast<std::uint32_t>(kBM), a.w.k);
  Fp8Sm86DensePipePreconvKernel<kBM, kStages, kPerTensor>
      <<<grid, kFp8PipeThreads, kSmem, s>>>(a, a_bf16, a_stride, l2_group);
  return true;
}

// Fused Gate+Up SwiGLU cp.async BF16 Tensor-Core GEMM over BF16 activations:
// BM=64, BN=64 (Gate+Up = 128 weight rows), BK=64, 2x4 warps (kMt=2, kNt=2) ->
// computes SiLU(gate) * up in registers without materializing gate/up intermediates.
inline constexpr int kFp8GluBN = 64;

template <int kStages>
constexpr std::uint32_t Fp8DensePipeGluSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kFp8PipeBMSmall * kFp8PipeBK * sizeof(__nv_bfloat16)) +
                                    (kStages * 2 * kFp8GluBN * kFp8PipeBK) +
                                    (kStages * 2 * kFp8GluBN * sizeof(float)));
}

template <int kStages, bool kPerTensor>
__global__ void __launch_bounds__(kFp8PipeThreads, kStages == 2 ? 2 : 1)
    Fp8Sm86DensePipeGluKernel(const Args a, const __nv_bfloat16* __restrict__ a_bf16,
                              const std::uint64_t a_stride, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kBM = kFp8PipeBMSmall;       // 64
  constexpr int kMt = (kBM / 2) / 16;        // 2
  constexpr int kNt = (kFp8GluBN / 4) / 8;   // 2
  extern __shared__ __align__(16) std::uint8_t dense_smem[];
  auto* const as_base = reinterpret_cast<__nv_bfloat16*>(dense_smem);
  std::uint8_t* const bg_base =
      dense_smem + (kStages * kBM * kFp8PipeBK * sizeof(__nv_bfloat16));
  std::uint8_t* const bu_base = bg_base + (kStages * kFp8GluBN * kFp8PipeBK);
  auto* const scg_base = reinterpret_cast<float*>(bu_base + (kStages * kFp8GluBN * kFp8PipeBK));
  auto* const scu_base = scg_base + (kStages * kFp8GluBN);

  const auto as_stage = [&](int stage) -> __nv_bfloat16* {
    return as_base + (stage * kBM * kFp8PipeBK);
  };
  const auto bg_stage = [&](int stage) -> std::uint8_t* {
    return bg_base + (stage * kFp8GluBN * kFp8PipeBK);
  };
  const auto bu_stage = [&](int stage) -> std::uint8_t* {
    return bu_base + (stage * kFp8GluBN * kFp8PipeBK);
  };
  const auto scg_stage = [&](int stage) -> float* { return scg_base + (stage * kFp8GluBN); };
  const auto scu_stage = [&](int stage) -> float* { return scu_base + (stage * kFp8GluBN); };

  const std::uint32_t grid_n = gridDim.x;
  const std::uint32_t grid_m = gridDim.y;
  const std::uint32_t linear = (blockIdx.y * grid_n) + blockIdx.x;
  const std::uint32_t tiles_per_group = l2_group * grid_n;
  const std::uint32_t group_id = linear / tiles_per_group;
  const std::uint32_t first_m = group_id * l2_group;
  const std::uint32_t group_m = min(grid_m - first_m, l2_group);
  const std::uint32_t in_group = linear % tiles_per_group;
  const std::uint32_t tile_m = first_m + (in_group % group_m);
  const std::uint32_t tile_n = in_group / group_m;

  const std::uint32_t m0 = tile_m * static_cast<std::uint32_t>(kBM);
  const std::uint32_t n0 = tile_n * static_cast<std::uint32_t>(kFp8GluBN);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;
  const std::uint32_t wn = warp_id & 3U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t k = a.w.k;
  const std::uint32_t steps = k / kFp8PipeBK;
  const std::uint32_t per_projection = a.w.rows_per_scale;
  const std::uint32_t grid_cols = k >> 7U;

  const std::uint32_t br = tid >> 2U;    // 0..63
  const std::uint32_t col16 = tid & 3U;  // 0..3
  const std::uint32_t arow0 = tid >> 3U; // 0..31
  const std::uint32_t acol8 = tid & 7U;  // 0..7
  const bool a_full = (m0 + static_cast<std::uint32_t>(kBM)) <= a.rows;
  const __nv_bfloat16* const a_bf16_base =
      a_bf16 + (static_cast<std::uint64_t>(m0 + arow0) * a_stride) + (acol8 * 8U);
  const std::uint64_t a_stride32 = static_cast<std::uint64_t>(32U) * a_stride;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  constexpr float kE4m3ScaleFix = 1.0f;
#else
  constexpr float kE4m3ScaleFix = 256.0f;
#endif
  const std::uint32_t row_b_base = (wn * 16U) + g;
  const std::uint32_t a_row_base = (wm * 32U) + (lane & 15U);
  const std::uint32_t lane_c8 = lane >> 4U;
  const std::uint32_t lane_r7 = lane & 7U;

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kFp8PipeBK;
    const std::uint32_t swz_c16 = col16 ^ (br & 3U);
    const std::uint32_t bn = n0 + br;
    std::uint8_t* const bg_dst = bg_stage(stage) + (br * kFp8PipeBK) + (swz_c16 * 16U);
    std::uint8_t* const bu_dst = bu_stage(stage) + (br * kFp8PipeBK) + (swz_c16 * 16U);
    if (bn < a.outputs) {
      Fp8CpAsync16(bg_dst, a.w.data + (static_cast<std::uint64_t>(a.first + bn) * k) + k0 +
                               (col16 * 16U));
      Fp8CpAsync16(bu_dst, a.w2.data + (static_cast<std::uint64_t>(a.first2 + bn) * k) + k0 +
                               (col16 * 16U));
    } else {
      *reinterpret_cast<uint4*>(bg_dst) = make_uint4(0U, 0U, 0U, 0U);
      *reinterpret_cast<uint4*>(bu_dst) = make_uint4(0U, 0U, 0U, 0U);
    }
    __nv_bfloat16* const a_stage = as_stage(stage);
    const __nv_bfloat16* a_src = a_bf16_base + k0;
    if (a_full) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
        const std::uint32_t s_c8 = acol8 ^ (r & 7U);
        Fp8CpAsync16(a_stage + (r * kFp8PipeBK) + (s_c8 * 8U), a_src);
        a_src += a_stride32;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
        const std::uint32_t s_c8 = acol8 ^ (r & 7U);
        __nv_bfloat16* const a_dst = a_stage + (r * kFp8PipeBK) + (s_c8 * 8U);
        if (m0 + r < a.rows) {
          Fp8CpAsync16(a_dst, a_src);
        } else {
          *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
        }
        a_src += a_stride32;
      }
    }
    Fp8CpAsyncCommit();
    if constexpr (!kPerTensor) {
      if (tid < static_cast<std::uint32_t>(kFp8GluBN * 2)) {
        const bool is_up = tid >= static_cast<std::uint32_t>(kFp8GluBN);
        const std::uint32_t idx = is_up ? (tid - static_cast<std::uint32_t>(kFp8GluBN)) : tid;
        const Operand& op = is_up ? a.w2 : a.w;
        const std::uint32_t first = is_up ? a.first2 : a.first;
        float sc = 0.0f;
        if (n0 + idx < a.outputs) {
          const std::uint32_t b_row = first + n0 + idx;
          const float b_sc = __ldg(reinterpret_cast<const float*>(op.scales) +
                                   (static_cast<std::uint64_t>(b_row >> 7U) * grid_cols) +
                                   (k0 >> 7U));
          sc = b_sc * RowScale(op, b_row);
        }
        if (is_up) {
          scu_stage(stage)[idx] = sc;
        } else {
          scg_stage(stage)[idx] = sc;
        }
      }
    }
  };

  float cg[kMt][kNt][4];
  float cu[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        cg[mt][nt][l] = 0.0f;
        cu[mt][nt][l] = 0.0f;
      }
    }

  float blkg[kPerTensor ? 1 : kMt][kPerTensor ? 1 : kNt][4];
  float blku[kPerTensor ? 1 : kMt][kPerTensor ? 1 : kNt][4];
  if constexpr (!kPerTensor) {
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
          blkg[mt][nt][l] = 0.0f;
          blku[mt][nt][l] = 0.0f;
        }
      }
  }

  float wg_pow2[kNt];
  float wu_pow2[kNt];
  if constexpr (kPerTensor) {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t bn = n0 + row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
      float sg = 0.0f;
      float su = 0.0f;
      if (bn < a.outputs) {
        const std::uint32_t rg = a.first + bn;
        const std::uint32_t ru = a.first2 + bn;
        const std::uint32_t pg = rg < per_projection ? 0U : (rg / per_projection);
        const std::uint32_t pu = ru < per_projection ? 0U : (ru / per_projection);
        sg = __ldg(reinterpret_cast<const float*>(a.w.scales) + pg) * RowScale(a.w, rg);
        su = __ldg(reinterpret_cast<const float*>(a.w2.scales) + pu) * RowScale(a.w2, ru);
      }
      float unused_mg = 0.0f, unused_mu = 0.0f;
      SplitFp8Scale(sg, kE4m3ScaleFix, wg_pow2[nt], unused_mg);
      SplitFp8Scale(su, kE4m3ScaleFix, wu_pow2[nt], unused_mu);
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      wg_pow2[nt] = 0.0f;
      wu_pow2[nt] = 0.0f;
    }
  }

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_loads(static_cast<std::uint32_t>(s), s);
    } else {
      Fp8CpAsyncCommit();
    }
  }

  for (std::uint32_t st = 0; st < steps; ++st) {
    Fp8CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    if (nxt_st < steps) {
      issue_loads(nxt_st, static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages)));
    } else {
      Fp8CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const __nv_bfloat16* const a_cur = as_stage(cur);
    const std::uint8_t* const bg_cur = bg_stage(cur);
    const std::uint8_t* const bu_cur = bu_stage(cur);
    if constexpr (!kPerTensor) {
      if ((st & 1U) == 0U) {
        const float* const scg_cur = scg_stage(cur);
        const float* const scu_cur = scu_stage(cur);
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const std::uint32_t rb = row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
          float unused_mg = 0.0f, unused_mu = 0.0f;
          SplitFp8Scale(scg_cur[rb], kE4m3ScaleFix, wg_pow2[nt], unused_mg);
          SplitFp8Scale(scu_cur[rb], kE4m3ScaleFix, wu_pow2[nt], unused_mu);
        }
      }
    }

#pragma unroll
    for (int kk = 0; kk < kFp8PipeBK; kk += 16) {
      const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
      std::uint32_t af[2][4];
      Fp8LdMatrix4(af[0], a_cur + (a_row_base * kFp8PipeBK) + (s_c8 * 8U));
      Fp8LdMatrix4(af[1], a_cur + ((a_row_base + 16U) * kFp8PipeBK) + (s_c8 * 8U));
      const std::uint32_t c16 = static_cast<std::uint32_t>(kk) >> 4U;
      std::uint32_t bg0[kNt], bg1[kNt], bu0[kNt], bu1[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t rb = row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
        const std::uint32_t swz_c16 = c16 ^ (rb & 3U);
        const std::uint32_t boff = (rb * kFp8PipeBK) + (swz_c16 * 16U) + (q * 2U);
        E4m3QuadToBf16Scaled(*reinterpret_cast<const std::uint16_t*>(bg_cur + boff),
                             *reinterpret_cast<const std::uint16_t*>(bg_cur + boff + 8U), wg_pow2[nt],
                             bg0[nt], bg1[nt]);
        E4m3QuadToBf16Scaled(*reinterpret_cast<const std::uint16_t*>(bu_cur + boff),
                             *reinterpret_cast<const std::uint16_t*>(bu_cur + boff + 8U), wu_pow2[nt],
                             bu0[nt], bu1[nt]);
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          if constexpr (kPerTensor) {
            NvBf16Mma16816(cg[mt][nt], af[mt], bg0[nt], bg1[nt]);
            NvBf16Mma16816(cu[mt][nt], af[mt], bu0[nt], bu1[nt]);
          } else {
            NvBf16Mma16816(blkg[mt][nt], af[mt], bg0[nt], bg1[nt]);
            NvBf16Mma16816(blku[mt][nt], af[mt], bu0[nt], bu1[nt]);
          }
        }
      }
    }

    if constexpr (!kPerTensor) {
      if (((st & 1U) == 1U) || (st + 1U == steps)) {
        const float* const scg_cur = scg_stage(cur);
        const float* const scu_cur = scu_stage(cur);
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const std::uint32_t c_loc = (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
          const float2 bscg = *reinterpret_cast<const float2*>(scg_cur + c_loc);
          const float2 bscu = *reinterpret_cast<const float2*>(scu_cur + c_loc);
          float up0 = 0.0f, up1 = 0.0f, mg0 = 0.0f, mg1 = 0.0f, mu0 = 0.0f, mu1 = 0.0f;
          SplitFp8Scale(bscg.x, kE4m3ScaleFix, up0, mg0);
          SplitFp8Scale(bscg.y, kE4m3ScaleFix, up1, mg1);
          SplitFp8Scale(bscu.x, kE4m3ScaleFix, up0, mu0);
          SplitFp8Scale(bscu.y, kE4m3ScaleFix, up1, mu1);
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            cg[mt][nt][0] = fmaf(blkg[mt][nt][0], mg0, cg[mt][nt][0]);
            cg[mt][nt][1] = fmaf(blkg[mt][nt][1], mg1, cg[mt][nt][1]);
            cg[mt][nt][2] = fmaf(blkg[mt][nt][2], mg0, cg[mt][nt][2]);
            cg[mt][nt][3] = fmaf(blkg[mt][nt][3], mg1, cg[mt][nt][3]);
            cu[mt][nt][0] = fmaf(blku[mt][nt][0], mu0, cu[mt][nt][0]);
            cu[mt][nt][1] = fmaf(blku[mt][nt][1], mu1, cu[mt][nt][1]);
            cu[mt][nt][2] = fmaf(blku[mt][nt][2], mu0, cu[mt][nt][2]);
            cu[mt][nt][3] = fmaf(blku[mt][nt][3], mu1, cu[mt][nt][3]);
            blkg[mt][nt][0] = 0.0f;
            blkg[mt][nt][1] = 0.0f;
            blkg[mt][nt][2] = 0.0f;
            blkg[mt][nt][3] = 0.0f;
            blku[mt][nt][0] = 0.0f;
            blku[mt][nt][1] = 0.0f;
            blku[mt][nt][2] = 0.0f;
            blku[mt][nt][3] = 0.0f;
          }
        }
      }
    }
  }
  Fp8CpAsyncWait<0>();

  auto store_pair = [&](std::uint32_t row_out, std::uint32_t col, float g0, float u0, float g1,
                        float u1) {
    if (row_out >= a.rows || col >= a.outputs) return;
    const float v0 = Sm86Glu(a.glu, g0, u0, a.limit);
    const float v1 = Sm86Glu(a.glu, g1, u1, a.limit);
    float* const dst = a.y + (static_cast<std::uint64_t>(row_out) * a.y_stride) + col;
    if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
      *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
    } else {
      dst[0] = v0;
      if (col + 1U < a.outputs) dst[1] = v1;
    }
  };

#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const std::uint32_t col = n0 + (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
    float sg0 = 1.0f, sg1 = 1.0f, su0 = 1.0f, su1 = 1.0f;
    if constexpr (kPerTensor) {
      if (col < a.outputs) {
        const std::uint32_t rg = a.first + col;
        const std::uint32_t ru = a.first2 + col;
        const std::uint32_t pg = rg < per_projection ? 0U : (rg / per_projection);
        const std::uint32_t pu = ru < per_projection ? 0U : (ru / per_projection);
        float unused_p = 0.0f;
        SplitFp8Scale(__ldg(reinterpret_cast<const float*>(a.w.scales) + pg) * RowScale(a.w, rg),
                      kE4m3ScaleFix, unused_p, sg0);
        SplitFp8Scale(__ldg(reinterpret_cast<const float*>(a.w2.scales) + pu) * RowScale(a.w2, ru),
                      kE4m3ScaleFix, unused_p, su0);
      }
      if (col + 1U < a.outputs) {
        const std::uint32_t rg = a.first + col + 1U;
        const std::uint32_t ru = a.first2 + col + 1U;
        const std::uint32_t pg = rg < per_projection ? 0U : (rg / per_projection);
        const std::uint32_t pu = ru < per_projection ? 0U : (ru / per_projection);
        float unused_p = 0.0f;
        SplitFp8Scale(__ldg(reinterpret_cast<const float*>(a.w.scales) + pg) * RowScale(a.w, rg),
                      kE4m3ScaleFix, unused_p, sg1);
        SplitFp8Scale(__ldg(reinterpret_cast<const float*>(a.w2.scales) + pu) * RowScale(a.w2, ru),
                      kE4m3ScaleFix, unused_p, su1);
      }
    }
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t r0 = m0 + (wm * 32U) + (static_cast<std::uint32_t>(mt) * 16U) + g;
      if constexpr (kPerTensor) {
        store_pair(r0, col, cg[mt][nt][0] * sg0, cu[mt][nt][0] * su0, cg[mt][nt][1] * sg1,
                   cu[mt][nt][1] * su1);
        store_pair(r0 + 8U, col, cg[mt][nt][2] * sg0, cu[mt][nt][2] * su0, cg[mt][nt][3] * sg1,
                   cu[mt][nt][3] * su1);
      } else {
        store_pair(r0, col, cg[mt][nt][0], cu[mt][nt][0], cg[mt][nt][1], cu[mt][nt][1]);
        store_pair(r0 + 8U, col, cg[mt][nt][2], cu[mt][nt][2], cg[mt][nt][3], cu[mt][nt][3]);
      }
    }
  }
#else
  (void)a;
  (void)a_bf16;
  (void)a_stride;
  (void)l2_group;
#endif
}

template <int kStages, bool kPerTensor>
bool LaunchFp8Sm86GluInst(const Args& a, const __nv_bfloat16* a_bf16, std::uint64_t a_stride,
                          cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = Fp8DensePipeGluSharedBytes<kStages>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(Fp8Sm86DensePipeGluKernel<kStages, kPerTensor>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (!ok) (void)cudaGetLastError();
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
  }
  if (!ok) return false;
  const dim3 grid(Blocks(a.outputs, kFp8GluBN), Blocks(a.rows, kFp8PipeBMSmall));
  const std::uint32_t l2_group = Fp8DensePipeL2Group(device, grid.y, kFp8PipeBMSmall, a.w.k);
  Fp8Sm86DensePipeGluKernel<kStages, kPerTensor>
      <<<grid, kFp8PipeThreads, kSmem, s>>>(a, a_bf16, a_stride, l2_group);
  return true;
}

// Native kHwFp8 (sm_89+) non-TMA FP8 Tensor-Core (m16n8k32.row.col.f32.e4m3.e4m3.f32)
// dense prefill GEMM and fused Gate+Up SwiGLU for checkpoint-declared W8A8 weights.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void Fp8MmaE4m3F32(float (&d)[4], const std::uint32_t (&a)[4],
                                              std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// Per-row, per-128-element E4M3FN activation quantization matching D-126 /
// fp8::Quantize (s = max(max |x|, 1e-10) / 448; NaN propagates via s = NaN).
// 1 warp per (row, group_128), 8 warps per 256-thread CTA.
template <bool kBf16In>
__global__ void __launch_bounds__(256)
    QuantizeFp8MmaInputKernel(const float* __restrict__ x, const __nv_bfloat16* __restrict__ x_bf16,
                              std::uint64_t x_stride, std::uint32_t rows, std::uint32_t k,
                              std::uint8_t* __restrict__ a_q, float* __restrict__ a_sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const std::uint32_t groups = k >> 7U;
  const std::uint64_t total_groups = static_cast<std::uint64_t>(rows) * groups;
  const std::uint32_t warp_in_cta = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;

  for (std::uint64_t g = (static_cast<std::uint64_t>(blockIdx.x) * 8U) + warp_in_cta;
       g < total_groups; g += static_cast<std::uint64_t>(gridDim.x) * 8U) {
    const auto row = static_cast<std::uint32_t>(g / groups);
    const auto grp = static_cast<std::uint32_t>(g % groups);
    const std::uint32_t col = (grp << 7U) + (lane << 2U);
    float4 v;
    if constexpr (kBf16In) {
      const auto* const p = reinterpret_cast<const uint2*>(
          x_bf16 + (static_cast<std::uint64_t>(row) * x_stride) + col);
      const uint2 raw = __ldg(p);
      const auto* const h = reinterpret_cast<const __nv_bfloat16*>(&raw);
      v = make_float4(__bfloat162float(h[0]), __bfloat162float(h[1]), __bfloat162float(h[2]),
                      __bfloat162float(h[3]));
    } else {
      v = __ldg(reinterpret_cast<const float4*>(
          x + (static_cast<std::uint64_t>(row) * x_stride) + col));
    }
    const bool bad = !(v.x == v.x && v.y == v.y && v.z == v.z && v.w == v.w);
    const bool row_nan = __any_sync(0xFFFFFFFFU, bad);
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, off));
    }
    float s = fmaxf(m, 1e-10f) * (1.0f / 448.0f);
    std::uint32_t word = 0U;
    if (row_nan) {
      s = nanf("");
    } else {
      const float inv_s = 1.0f / s;
      const __nv_fp8x2_storage_t lo =
          __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv_s, v.y * inv_s), __NV_SATFINITE,
                                   __NV_E4M3);
      const __nv_fp8x2_storage_t hi =
          __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv_s, v.w * inv_s), __NV_SATFINITE,
                                   __NV_E4M3);
      word = static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16U);
    }
    *reinterpret_cast<std::uint32_t*>(a_q + (static_cast<std::uint64_t>(row) * k) + col) = word;
    if (lane == 0U) {
      a_sc[g] = s;
    }
  }
#else
  (void)x;
  (void)x_bf16;
  (void)x_stride;
  (void)rows;
  (void)k;
  (void)a_q;
  (void)a_sc;
#endif
}

template <int kBM, int kStages>
constexpr std::uint32_t Fp8MmaDensePipeSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kFp8PipeBK) +
                                    (kStages * kFp8PipeBN * kFp8PipeBK) +
                                    (kStages * (kFp8PipeBN + kBM) * sizeof(float)));
}

template <int kBM, int kStages, bool kPerTensor>
__global__ void __launch_bounds__(kFp8PipeThreads, kBM == 64 ? 2 : 1)
    Fp8MmaDensePipeKernel(const Args a, const std::uint8_t* __restrict__ a_q,
                          const float* __restrict__ a_sc, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  static_assert(kBM == 64 || kBM == 128);
  constexpr int kMt = (kBM / 2) / 16;         // 2 (BM=64) or 4 (BM=128)
  constexpr int kNt = (kFp8PipeBN / 4) / 8;   // 4
  constexpr int kATiles = kBM / 64;           // 1 or 2
  extern __shared__ __align__(16) std::uint8_t dense_smem[];
  std::uint8_t* const as_base = dense_smem;
  std::uint8_t* const bc_base = as_base + (kStages * kBM * kFp8PipeBK);
  auto* const b_scales_base =
      reinterpret_cast<float*>(bc_base + (kStages * kFp8PipeBN * kFp8PipeBK));
  auto* const a_scales_base = b_scales_base + (kStages * kFp8PipeBN);

  const auto as_stage = [&](int stage) -> std::uint8_t* {
    return as_base + (stage * kBM * kFp8PipeBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return bc_base + (stage * kFp8PipeBN * kFp8PipeBK);
  };
  const auto sc_stage = [&](int stage) -> float* {
    return b_scales_base + (stage * kFp8PipeBN);
  };
  const auto asc_stage = [&](int stage) -> float* { return a_scales_base + (stage * kBM); };

  const Operand& w = a.w;
  const std::uint32_t grid_n = gridDim.x;
  const std::uint32_t grid_m = gridDim.y;
  const std::uint32_t linear = (blockIdx.y * grid_n) + blockIdx.x;
  const std::uint32_t tiles_per_group = l2_group * grid_n;
  const std::uint32_t group_id = linear / tiles_per_group;
  const std::uint32_t first_m = group_id * l2_group;
  const std::uint32_t group_m = min(grid_m - first_m, l2_group);
  const std::uint32_t in_group = linear % tiles_per_group;
  const std::uint32_t tile_m = first_m + (in_group % group_m);
  const std::uint32_t tile_n = in_group / group_m;

  const std::uint32_t m0 = tile_m * static_cast<std::uint32_t>(kBM);
  const std::uint32_t n0 = tile_n * static_cast<std::uint32_t>(kFp8PipeBN);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;
  const std::uint32_t wn = warp_id & 3U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t steps = w.k / kFp8PipeBK;
  const std::uint32_t per_projection = w.rows_per_scale;
  const std::uint32_t grid_cols = w.k >> 7U;

  const std::uint32_t row0 = tid >> 2U;    // 0..63
  const std::uint32_t col16 = tid & 3U;    // 0..3
  const bool a_full = (m0 + static_cast<std::uint32_t>(kBM)) <= a.rows;
  const std::uint8_t* const a_q_base =
      a_q + (static_cast<std::uint64_t>(m0 + row0) * w.k) + (col16 * 16U);
  const std::uint64_t a_stride64 = static_cast<std::uint64_t>(64U) * w.k;

  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t a_lane_c16 = lane >> 4U;
  const std::uint32_t b_m = lane >> 3U;
  const std::uint32_t b_r_off = ((b_m >> 1U) * 8U) + (lane & 7U);
  const std::uint32_t b_lane_c16 = b_m & 1U;
  const std::uint32_t b_row_base = (wn * 32U) + b_r_off;

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kFp8PipeBK;
    std::uint8_t* const bc = bc_stage(stage);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const std::uint32_t r = row0 + (static_cast<std::uint32_t>(i) * 64U);
      const std::uint32_t swz_c16 = col16 ^ ((r >> 1U) & 3U);
      std::uint8_t* const b_dst = bc + (r * kFp8PipeBK) + (swz_c16 * 16U);
      const std::uint32_t bn = n0 + r;
      if (bn < a.outputs) {
        const std::uint32_t b_row = a.first + bn;
        Fp8CpAsync16(b_dst, w.data + (static_cast<std::uint64_t>(b_row) * w.k) + k0 + (col16 * 16U));
      } else {
        *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
      }
    }
    std::uint8_t* const as = as_stage(stage);
    const std::uint8_t* a_src = a_q_base + k0;
    if (a_full) {
#pragma unroll
      for (int i = 0; i < kATiles; ++i) {
        const std::uint32_t r = row0 + (static_cast<std::uint32_t>(i) * 64U);
        const std::uint32_t swz_c16 = col16 ^ ((r >> 1U) & 3U);
        Fp8CpAsync16(as + (r * kFp8PipeBK) + (swz_c16 * 16U), a_src);
        a_src += a_stride64;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kATiles; ++i) {
        const std::uint32_t r = row0 + (static_cast<std::uint32_t>(i) * 64U);
        const std::uint32_t swz_c16 = col16 ^ ((r >> 1U) & 3U);
        std::uint8_t* const a_dst = as + (r * kFp8PipeBK) + (swz_c16 * 16U);
        if (m0 + r < a.rows) {
          Fp8CpAsync16(a_dst, a_src);
        } else {
          *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
        }
        a_src += a_stride64;
      }
    }
    Fp8CpAsyncCommit();
    if ((st & 1U) == 1U) {
      const std::uint32_t k_grp = st >> 1U;
      if (tid < static_cast<std::uint32_t>(kFp8PipeBN)) {
        float sc = 0.0f;
        const std::uint32_t bn = n0 + tid;
        if (bn < a.outputs) {
          const std::uint32_t b_row = a.first + bn;
          float b_sc = 1.0f;
          if constexpr (kPerTensor) {
            const std::uint32_t proj = b_row < per_projection ? 0U : (b_row / per_projection);
            b_sc = __ldg(reinterpret_cast<const float*>(w.scales) + proj);
          } else {
            b_sc = __ldg(reinterpret_cast<const float*>(w.scales) +
                         (static_cast<std::uint64_t>(b_row >> 7U) * grid_cols) + k_grp);
          }
          sc = b_sc * RowScale(w, b_row);
        }
        sc_stage(stage)[tid] = sc;
      } else if (tid < static_cast<std::uint32_t>(kFp8PipeBN + kBM)) {
        const std::uint32_t r = tid - static_cast<std::uint32_t>(kFp8PipeBN);
        asc_stage(stage)[r] =
            (m0 + r < a.rows)
                ? __ldg(a_sc + (static_cast<std::uint64_t>(m0 + r) * grid_cols) + k_grp)
                : 0.0f;
      }
    }
  };

  float c[kMt][kNt][4];
  float blk[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        c[mt][nt][l] = 0.0f;
        blk[mt][nt][l] = 0.0f;
      }

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_loads(static_cast<std::uint32_t>(s), s);
    } else {
      Fp8CpAsyncCommit();
    }
  }

  for (std::uint32_t st = 0; st < steps; ++st) {
    Fp8CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt = st + static_cast<std::uint32_t>(kStages - 1);
    if (nxt < steps) {
      issue_loads(nxt, static_cast<int>(nxt % static_cast<std::uint32_t>(kStages)));
    } else {
      Fp8CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const std::uint8_t* const a_cur = as_stage(cur);
    const std::uint8_t* const bc_cur = bc_stage(cur);

#pragma unroll
    for (int kk = 0; kk < kFp8PipeBK; kk += 32) {
      const std::uint32_t c0 = static_cast<std::uint32_t>(kk) >> 4U;
      const std::uint32_t a_c16 = c0 + a_lane_c16;
      const std::uint32_t b_c16 = c0 + b_lane_c16;
      std::uint32_t af[2][4];
      std::uint32_t bf[2][4];
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const std::uint32_t rb = b_row_base + (static_cast<std::uint32_t>(np) * 16U);
        const std::uint32_t b_swz = b_c16 ^ ((rb >> 1U) & 3U);
        Fp8LdMatrix4(bf[np], bc_cur + (rb * kFp8PipeBK) + (b_swz * 16U));
      }
      {
        const std::uint32_t a_swz = a_c16 ^ ((a_row_base >> 1U) & 3U);
        Fp8LdMatrix4(af[0], a_cur + (a_row_base * kFp8PipeBK) + (a_swz * 16U));
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          const std::uint32_t ra_nxt = a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U);
          const std::uint32_t a_swz = a_c16 ^ ((ra_nxt >> 1U) & 3U);
          Fp8LdMatrix4(af[(mt + 1) & 1], a_cur + (ra_nxt * kFp8PipeBK) + (a_swz * 16U));
        }
        Fp8MmaE4m3F32(blk[mt][0], af[mt & 1], bf[0][0], bf[0][1]);
        Fp8MmaE4m3F32(blk[mt][1], af[mt & 1], bf[0][2], bf[0][3]);
        Fp8MmaE4m3F32(blk[mt][2], af[mt & 1], bf[1][0], bf[1][1]);
        Fp8MmaE4m3F32(blk[mt][3], af[mt & 1], bf[1][2], bf[1][3]);
      }
    }

    if ((st & 1U) == 1U) {
      const float* const sc_cur = sc_stage(cur);
      const float* const asc_cur = asc_stage(cur);
      float2 bsc[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t c_loc = (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        bsc[nt] = *reinterpret_cast<const float2*>(sc_cur + c_loc);
      }
      float asc0[kMt];
      float asc1[kMt];
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 =
            (wm * static_cast<std::uint32_t>(kBM / 2)) + (static_cast<std::uint32_t>(mt) * 16U) + g;
        asc0[mt] = asc_cur[r0];
        asc1[mt] = asc_cur[r0 + 8U];
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          c[mt][nt][0] = fmaf(blk[mt][nt][0], asc0[mt] * bsc[nt].x, c[mt][nt][0]);
          c[mt][nt][1] = fmaf(blk[mt][nt][1], asc0[mt] * bsc[nt].y, c[mt][nt][1]);
          c[mt][nt][2] = fmaf(blk[mt][nt][2], asc1[mt] * bsc[nt].x, c[mt][nt][2]);
          c[mt][nt][3] = fmaf(blk[mt][nt][3], asc1[mt] * bsc[nt].y, c[mt][nt][3]);
          blk[mt][nt][0] = 0.0f;
          blk[mt][nt][1] = 0.0f;
          blk[mt][nt][2] = 0.0f;
          blk[mt][nt][3] = 0.0f;
        }
      }
    }
  }
  Fp8CpAsyncWait<0>();

  auto store_pair = [&](std::uint32_t row_out, std::uint32_t col, float v0, float v1) {
    if (row_out >= a.rows || col >= a.outputs) return;
    float* const dst = a.y + (static_cast<std::uint64_t>(row_out) * a.y_stride) + col;
    if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
      *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
    } else {
      dst[0] = v0;
      if (col + 1U < a.outputs) dst[1] = v1;
    }
  };

#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const std::uint32_t col = n0 + (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                               (static_cast<std::uint32_t>(mt) * 16U) + g;
      store_pair(r0, col, c[mt][nt][0], c[mt][nt][1]);
      store_pair(r0 + 8U, col, c[mt][nt][2], c[mt][nt][3]);
    }
  }
#else
  (void)a;
  (void)a_q;
  (void)a_sc;
  (void)l2_group;
#endif
}

template <int kBM, int kStages, bool kPerTensor>
bool LaunchFp8MmaPipeInst(const Args& a, const std::uint8_t* a_q, const float* a_sc,
                          cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = Fp8MmaDensePipeSharedBytes<kBM, kStages>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(Fp8MmaDensePipeKernel<kBM, kStages, kPerTensor>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (!ok) (void)cudaGetLastError();
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
  }
  if (!ok) return false;
  const dim3 grid(Blocks(a.outputs, kFp8PipeBN), Blocks(a.rows, static_cast<std::uint32_t>(kBM)));
  const std::uint32_t l2_group =
      Fp8DensePipeL2Group(device, grid.y, static_cast<std::uint32_t>(kBM), a.w.k);
  Fp8MmaDensePipeKernel<kBM, kStages, kPerTensor>
      <<<grid, kFp8PipeThreads, kSmem, s>>>(a, a_q, a_sc, l2_group);
  return true;
}

template <int kStages>
constexpr std::uint32_t Fp8MmaDensePipeGluSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kFp8PipeBMSmall * kFp8PipeBK) +
                                    (kStages * 2 * kFp8GluBN * kFp8PipeBK) +
                                    (kStages * ((2 * kFp8GluBN) + kFp8PipeBMSmall) * sizeof(float)));
}

template <int kStages, bool kPerTensor>
__global__ void __launch_bounds__(kFp8PipeThreads, 2)
    Fp8MmaDensePipeGluKernel(const Args a, const std::uint8_t* __restrict__ a_q,
                             const float* __restrict__ a_sc, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  constexpr int kBM = kFp8PipeBMSmall;      // 64
  constexpr int kMt = (kBM / 2) / 16;       // 2
  constexpr int kNt = (kFp8GluBN / 4) / 8;  // 2
  extern __shared__ __align__(16) std::uint8_t dense_smem[];
  std::uint8_t* const as_base = dense_smem;
  std::uint8_t* const bg_base = as_base + (kStages * kBM * kFp8PipeBK);
  std::uint8_t* const bu_base = bg_base + (kStages * kFp8GluBN * kFp8PipeBK);
  auto* const scg_base = reinterpret_cast<float*>(bu_base + (kStages * kFp8GluBN * kFp8PipeBK));
  auto* const scu_base = scg_base + (kStages * kFp8GluBN);
  auto* const asc_base = scu_base + (kStages * kFp8GluBN);

  const auto as_stage = [&](int stage) -> std::uint8_t* {
    return as_base + (stage * kBM * kFp8PipeBK);
  };
  const auto bg_stage = [&](int stage) -> std::uint8_t* {
    return bg_base + (stage * kFp8GluBN * kFp8PipeBK);
  };
  const auto bu_stage = [&](int stage) -> std::uint8_t* {
    return bu_base + (stage * kFp8GluBN * kFp8PipeBK);
  };
  const auto scg_stage = [&](int stage) -> float* { return scg_base + (stage * kFp8GluBN); };
  const auto scu_stage = [&](int stage) -> float* { return scu_base + (stage * kFp8GluBN); };
  const auto asc_stage = [&](int stage) -> float* { return asc_base + (stage * kBM); };

  const std::uint32_t grid_n = gridDim.x;
  const std::uint32_t grid_m = gridDim.y;
  const std::uint32_t linear = (blockIdx.y * grid_n) + blockIdx.x;
  const std::uint32_t tiles_per_group = l2_group * grid_n;
  const std::uint32_t group_id = linear / tiles_per_group;
  const std::uint32_t first_m = group_id * l2_group;
  const std::uint32_t group_m = min(grid_m - first_m, l2_group);
  const std::uint32_t in_group = linear % tiles_per_group;
  const std::uint32_t tile_m = first_m + (in_group % group_m);
  const std::uint32_t tile_n = in_group / group_m;

  const std::uint32_t m0 = tile_m * static_cast<std::uint32_t>(kBM);
  const std::uint32_t n0 = tile_n * static_cast<std::uint32_t>(kFp8GluBN);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;
  const std::uint32_t wn = warp_id & 3U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t k = a.w.k;
  const std::uint32_t steps = k / kFp8PipeBK;
  const std::uint32_t per_projection = a.w.rows_per_scale;
  const std::uint32_t grid_cols = k >> 7U;

  const std::uint32_t row0 = tid >> 2U;   // 0..63
  const std::uint32_t col16 = tid & 3U;   // 0..3
  const std::uint32_t swz_row = col16 ^ ((row0 >> 1U) & 3U);
  const bool a_live = (m0 + row0) < a.rows;
  const bool b_live = (n0 + row0) < a.outputs;
  const std::uint8_t* const a_q_row =
      a_q + (static_cast<std::uint64_t>(m0 + row0) * k) + (col16 * 16U);

  const std::uint32_t a_row_base = (wm * 32U) + (lane & 15U);
  const std::uint32_t a_lane_c16 = lane >> 4U;
  const std::uint32_t b_m = lane >> 3U;
  const std::uint32_t b_r_off = ((b_m >> 1U) * 8U) + (lane & 7U);
  const std::uint32_t b_lane_c16 = b_m & 1U;
  const std::uint32_t b_row_base = (wn * 16U) + b_r_off;

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kFp8PipeBK;
    const std::uint32_t off = (row0 * kFp8PipeBK) + (swz_row * 16U);
    std::uint8_t* const bg_dst = bg_stage(stage) + off;
    std::uint8_t* const bu_dst = bu_stage(stage) + off;
    if (b_live) {
      const std::uint32_t bn = n0 + row0;
      Fp8CpAsync16(bg_dst, a.w.data + (static_cast<std::uint64_t>(a.first + bn) * k) + k0 +
                               (col16 * 16U));
      Fp8CpAsync16(bu_dst, a.w2.data + (static_cast<std::uint64_t>(a.first2 + bn) * k) + k0 +
                               (col16 * 16U));
    } else {
      *reinterpret_cast<uint4*>(bg_dst) = make_uint4(0U, 0U, 0U, 0U);
      *reinterpret_cast<uint4*>(bu_dst) = make_uint4(0U, 0U, 0U, 0U);
    }
    std::uint8_t* const a_dst = as_stage(stage) + off;
    if (a_live) {
      Fp8CpAsync16(a_dst, a_q_row + k0);
    } else {
      *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
    }
    Fp8CpAsyncCommit();
    if ((st & 1U) == 1U) {
      const std::uint32_t k_grp = st >> 1U;
      if (tid < static_cast<std::uint32_t>(kFp8GluBN * 2)) {
        const bool is_up = tid >= static_cast<std::uint32_t>(kFp8GluBN);
        const std::uint32_t idx = is_up ? (tid - static_cast<std::uint32_t>(kFp8GluBN)) : tid;
        const Operand& op = is_up ? a.w2 : a.w;
        const std::uint32_t first = is_up ? a.first2 : a.first;
        float sc = 0.0f;
        if (n0 + idx < a.outputs) {
          const std::uint32_t b_row = first + n0 + idx;
          float b_sc = 1.0f;
          if constexpr (kPerTensor) {
            const std::uint32_t proj = b_row < per_projection ? 0U : (b_row / per_projection);
            b_sc = __ldg(reinterpret_cast<const float*>(op.scales) + proj);
          } else {
            b_sc = __ldg(reinterpret_cast<const float*>(op.scales) +
                         (static_cast<std::uint64_t>(b_row >> 7U) * grid_cols) + k_grp);
          }
          sc = b_sc * RowScale(op, b_row);
        }
        if (is_up) {
          scu_stage(stage)[idx] = sc;
        } else {
          scg_stage(stage)[idx] = sc;
        }
      } else if (tid < static_cast<std::uint32_t>((kFp8GluBN * 2) + kBM)) {
        const std::uint32_t r = tid - static_cast<std::uint32_t>(kFp8GluBN * 2);
        asc_stage(stage)[r] =
            (m0 + r < a.rows)
                ? __ldg(a_sc + (static_cast<std::uint64_t>(m0 + r) * grid_cols) + k_grp)
                : 0.0f;
      }
    }
  };

  float cg[kMt][kNt][4];
  float cu[kMt][kNt][4];
  float blkg[kMt][kNt][4];
  float blku[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        cg[mt][nt][l] = 0.0f;
        cu[mt][nt][l] = 0.0f;
        blkg[mt][nt][l] = 0.0f;
        blku[mt][nt][l] = 0.0f;
      }

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_loads(static_cast<std::uint32_t>(s), s);
    } else {
      Fp8CpAsyncCommit();
    }
  }

  for (std::uint32_t st = 0; st < steps; ++st) {
    Fp8CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt = st + static_cast<std::uint32_t>(kStages - 1);
    if (nxt < steps) {
      issue_loads(nxt, static_cast<int>(nxt % static_cast<std::uint32_t>(kStages)));
    } else {
      Fp8CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const std::uint8_t* const a_cur = as_stage(cur);
    const std::uint8_t* const bg_cur = bg_stage(cur);
    const std::uint8_t* const bu_cur = bu_stage(cur);

#pragma unroll
    for (int kk = 0; kk < kFp8PipeBK; kk += 32) {
      const std::uint32_t c0 = static_cast<std::uint32_t>(kk) >> 4U;
      const std::uint32_t a_c16 = c0 + a_lane_c16;
      const std::uint32_t b_c16 = c0 + b_lane_c16;
      const std::uint32_t b_swz = b_c16 ^ ((b_row_base >> 1U) & 3U);
      std::uint32_t bfg[4];
      std::uint32_t bfu[4];
      Fp8LdMatrix4(bfg, bg_cur + (b_row_base * kFp8PipeBK) + (b_swz * 16U));
      Fp8LdMatrix4(bfu, bu_cur + (b_row_base * kFp8PipeBK) + (b_swz * 16U));
      std::uint32_t af[2][4];
      {
        const std::uint32_t a_swz = a_c16 ^ ((a_row_base >> 1U) & 3U);
        Fp8LdMatrix4(af[0], a_cur + (a_row_base * kFp8PipeBK) + (a_swz * 16U));
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          const std::uint32_t ra_nxt = a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U);
          const std::uint32_t a_swz = a_c16 ^ ((ra_nxt >> 1U) & 3U);
          Fp8LdMatrix4(af[(mt + 1) & 1], a_cur + (ra_nxt * kFp8PipeBK) + (a_swz * 16U));
        }
        Fp8MmaE4m3F32(blkg[mt][0], af[mt & 1], bfg[0], bfg[1]);
        Fp8MmaE4m3F32(blkg[mt][1], af[mt & 1], bfg[2], bfg[3]);
        Fp8MmaE4m3F32(blku[mt][0], af[mt & 1], bfu[0], bfu[1]);
        Fp8MmaE4m3F32(blku[mt][1], af[mt & 1], bfu[2], bfu[3]);
      }
    }

    if ((st & 1U) == 1U) {
      const float* const scg_cur = scg_stage(cur);
      const float* const scu_cur = scu_stage(cur);
      const float* const asc_cur = asc_stage(cur);
      float2 bscg[kNt], bscu[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t c_loc = (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        bscg[nt] = *reinterpret_cast<const float2*>(scg_cur + c_loc);
        bscu[nt] = *reinterpret_cast<const float2*>(scu_cur + c_loc);
      }
      float asc0[kMt], asc1[kMt];
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 = (wm * 32U) + (static_cast<std::uint32_t>(mt) * 16U) + g;
        asc0[mt] = asc_cur[r0];
        asc1[mt] = asc_cur[r0 + 8U];
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          cg[mt][nt][0] = fmaf(blkg[mt][nt][0], asc0[mt] * bscg[nt].x, cg[mt][nt][0]);
          cg[mt][nt][1] = fmaf(blkg[mt][nt][1], asc0[mt] * bscg[nt].y, cg[mt][nt][1]);
          cg[mt][nt][2] = fmaf(blkg[mt][nt][2], asc1[mt] * bscg[nt].x, cg[mt][nt][2]);
          cg[mt][nt][3] = fmaf(blkg[mt][nt][3], asc1[mt] * bscg[nt].y, cg[mt][nt][3]);
          cu[mt][nt][0] = fmaf(blku[mt][nt][0], asc0[mt] * bscu[nt].x, cu[mt][nt][0]);
          cu[mt][nt][1] = fmaf(blku[mt][nt][1], asc0[mt] * bscu[nt].y, cu[mt][nt][1]);
          cu[mt][nt][2] = fmaf(blku[mt][nt][2], asc1[mt] * bscu[nt].x, cu[mt][nt][2]);
          cu[mt][nt][3] = fmaf(blku[mt][nt][3], asc1[mt] * bscu[nt].y, cu[mt][nt][3]);
          blkg[mt][nt][0] = 0.0f;
          blkg[mt][nt][1] = 0.0f;
          blkg[mt][nt][2] = 0.0f;
          blkg[mt][nt][3] = 0.0f;
          blku[mt][nt][0] = 0.0f;
          blku[mt][nt][1] = 0.0f;
          blku[mt][nt][2] = 0.0f;
          blku[mt][nt][3] = 0.0f;
        }
      }
    }
  }
  Fp8CpAsyncWait<0>();

  auto store_pair = [&](std::uint32_t row_out, std::uint32_t col, float g0, float u0, float g1,
                        float u1) {
    if (row_out >= a.rows || col >= a.outputs) return;
    const float v0 = Sm86Glu(a.glu, g0, u0, a.limit);
    const float v1 = Sm86Glu(a.glu, g1, u1, a.limit);
    float* const dst = a.y + (static_cast<std::uint64_t>(row_out) * a.y_stride) + col;
    if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
      *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
    } else {
      dst[0] = v0;
      if (col + 1U < a.outputs) dst[1] = v1;
    }
  };

#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const std::uint32_t col = n0 + (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t r0 = m0 + (wm * 32U) + (static_cast<std::uint32_t>(mt) * 16U) + g;
      store_pair(r0, col, cg[mt][nt][0], cu[mt][nt][0], cg[mt][nt][1], cu[mt][nt][1]);
      store_pair(r0 + 8U, col, cg[mt][nt][2], cu[mt][nt][2], cg[mt][nt][3], cu[mt][nt][3]);
    }
  }
#else
  (void)a;
  (void)a_q;
  (void)a_sc;
  (void)l2_group;
#endif
}

template <int kStages, bool kPerTensor>
bool LaunchFp8MmaGluInst(const Args& a, const std::uint8_t* a_q, const float* a_sc,
                         cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = Fp8MmaDensePipeGluSharedBytes<kStages>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(Fp8MmaDensePipeGluKernel<kStages, kPerTensor>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (!ok) (void)cudaGetLastError();
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
  }
  if (!ok) return false;
  const dim3 grid(Blocks(a.outputs, kFp8GluBN), Blocks(a.rows, kFp8PipeBMSmall));
  const std::uint32_t l2_group = Fp8DensePipeL2Group(device, grid.y, kFp8PipeBMSmall, a.w.k);
  Fp8MmaDensePipeGluKernel<kStages, kPerTensor>
      <<<grid, kFp8PipeThreads, kSmem, s>>>(a, a_q, a_sc, l2_group);
  return true;
}

// Pre-Hopper (sm_80..89) 4-bit affine INT8 Tensor-Core (m16n8k32, 272 TOPS on
// RTX 3080 Ti) DensePipe for AWQ, GPTQ (including act-order), and MLX-4bit:
//   w = s * (q - z) = s * (q - 8) + s * (8 - z)   [zero-point mode]
//   w = s * q + b   = s * (q - 8) + (b + 8 * s)   [bias mode]
// Per-BK=64 symmetric INT8 activation quantization computes (a_q8, a_d, a_sum)
// once (fusing act-order gather when w.input_order != nullptr).
inline constexpr int kAffI8BM = 128;
inline constexpr int kAffI8BMSmall = 64;
inline constexpr int kAffI8BN = 128;
inline constexpr int kAffI8BK = 64;
inline constexpr int kAffI8BBytes = kAffI8BK / 2;  // 32B/row of 4-bit codes
inline constexpr int kAffI8Threads = 256;

template <int kBM, int kStages>
constexpr std::uint32_t AffineInt8PipeSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kAffI8BK) + (kStages * kAffI8BN * kAffI8BBytes) +
                                    (kStages * ((kAffI8BN * 2) + (kBM * 2)) * sizeof(float)));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
inline constexpr std::uint32_t kAffNibSign4 =
    (0x08U << 24U) | (0x08U << 16U) | (0x08U << 8U) | 0x08U;

__device__ __forceinline__ void AffI8MmaS8(int (&d)[4], const std::uint32_t (&a)[4],
                                           std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Unpack 4 packed 4-bit nibbles (p16) to 4 signed int8 values (nibble - 8 in [-8..7]).
__device__ __forceinline__ std::uint32_t UnpackNibbles4S8(std::uint32_t p16) {
  const std::uint32_t lo = (p16 & 0x0FU) | (((p16 >> 4U) & 0x0FU) << 8U);
  const std::uint32_t hi = ((p16 >> 8U) & 0x0FU) | (((p16 >> 12U) & 0x0FU) << 8U);
  const std::uint32_t u = lo | (hi << 16U);
  const std::uint32_t t = u ^ kAffNibSign4;
  const std::uint32_t neg = t & kAffNibSign4;
  return t | (neg * 30U);
}

__device__ __forceinline__ float LoadAffineScaleElem(const std::uint8_t* ptr,
                                                     std::uint8_t scale_elem) {
  if (scale_elem == 3U) {
    return __ldg(reinterpret_cast<const float*>(ptr));
  }
  const auto u = __ldg(reinterpret_cast<const unsigned short*>(ptr));
  if (scale_elem == 2U) {
    return __uint_as_float(static_cast<std::uint32_t>(u) << 16U);
  }
  return __half2float(__ushort_as_half(u));
}

__device__ __forceinline__ std::uint32_t PackS8x4(float v0, float v1, float v2, float v3,
                                                  float inv) {
  const int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
  const int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
  const int q2 = max(-127, min(127, __float2int_rn(v2 * inv)));
  const int q3 = max(-127, min(127, __float2int_rn(v3 * inv)));
  return (static_cast<std::uint32_t>(q0) & 0xFFU) |
         ((static_cast<std::uint32_t>(q1) & 0xFFU) << 8U) |
         ((static_cast<std::uint32_t>(q2) & 0xFFU) << 16U) |
         ((static_cast<std::uint32_t>(q3) & 0xFFU) << 24U);
}
#endif

// Quantize rows x K activations (F32 or BF16, optionally permuted via order)
// into per-BK=64 symmetric INT8 (a_q8), F32 scale (a_d), and exact F32 block
// sum (a_sum). 16 threads cooperatively quantize one 64-element block.
template <bool kBf16In, bool kPermuted>
__global__ void __launch_bounds__(256)
    QuantizeAffineSm86Int8Kernel(const float* __restrict__ x_f32,
                                 const __nv_bfloat16* __restrict__ x_bf16,
                                 std::uint64_t x_stride, std::uint32_t rows, std::uint32_t k,
                                 const std::uint32_t* __restrict__ order,
                                 std::uint32_t* __restrict__ q_out, float* __restrict__ d_out,
                                 float* __restrict__ sum_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  const std::uint32_t steps = k >> 6U;
  const std::uint64_t total_blocks = static_cast<std::uint64_t>(rows) * steps;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub = tid & 15U;
  const std::uint32_t local_blk = tid >> 4U;
  const unsigned half_mask = (tid & 16U) ? (0xFFFFU << 16U) : 0xFFFFU;
  const std::uint64_t grid_stride = static_cast<std::uint64_t>(gridDim.x) * 16U;

  for (std::uint64_t blk = (static_cast<std::uint64_t>(blockIdx.x) * 16U) + local_blk;
       blk < total_blocks; blk += grid_stride) {
    const std::uint32_t row = static_cast<std::uint32_t>(blk / steps);
    const std::uint32_t st = static_cast<std::uint32_t>(blk % steps);
    const std::uint32_t k0 = st << 6U;
    const std::uint32_t k_sub = k0 + (sub * 4U);

    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    float v3 = 0.0f;
    if constexpr (kPermuted) {
      const uint4 idx = __ldg(reinterpret_cast<const uint4*>(order + k_sub));
      if constexpr (kBf16In) {
        const __nv_bfloat16* const xr = x_bf16 + (static_cast<std::uint64_t>(row) * x_stride);
        v0 = idx.x < k ? __bfloat162float(__ldg(xr + idx.x)) : 0.0f;
        v1 = idx.y < k ? __bfloat162float(__ldg(xr + idx.y)) : 0.0f;
        v2 = idx.z < k ? __bfloat162float(__ldg(xr + idx.z)) : 0.0f;
        v3 = idx.w < k ? __bfloat162float(__ldg(xr + idx.w)) : 0.0f;
      } else {
        const float* const xr = x_f32 + (static_cast<std::uint64_t>(row) * x_stride);
        v0 = idx.x < k ? __ldg(xr + idx.x) : 0.0f;
        v1 = idx.y < k ? __ldg(xr + idx.y) : 0.0f;
        v2 = idx.z < k ? __ldg(xr + idx.z) : 0.0f;
        v3 = idx.w < k ? __ldg(xr + idx.w) : 0.0f;
      }
    } else {
      if constexpr (kBf16In) {
        const __nv_bfloat16* const xr =
            x_bf16 + (static_cast<std::uint64_t>(row) * x_stride) + k_sub;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(xr));
        __nv_bfloat162 b0, b1;
        std::memcpy(&b0, &raw.x, sizeof(b0));
        std::memcpy(&b1, &raw.y, sizeof(b1));
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        v0 = f0.x;
        v1 = f0.y;
        v2 = f1.x;
        v3 = f1.y;
      } else {
        const float4 f4 = __ldg(reinterpret_cast<const float4*>(
            x_f32 + (static_cast<std::uint64_t>(row) * x_stride) + k_sub));
        v0 = f4.x;
        v1 = f4.y;
        v2 = f4.z;
        v3 = f4.w;
      }
    }

    const bool bad =
        !(v0 == v0 && v1 == v1 && v2 == v2 && v3 == v3) || isinf(v0) || isinf(v1) || isinf(v2) ||
        isinf(v3);
    const bool blk_bad = __ballot_sync(half_mask, bad) != 0U;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    float sum = (v0 + v1) + (v2 + v3);
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, off, 16));
      sum += __shfl_xor_sync(half_mask, sum, off, 16);
    }

    float inv = 0.0f;
    float d = 0.0f;
    constexpr float kMinAmax = 1e-30f;
    if (blk_bad) {
      d = __uint_as_float((0x7FU << 24U) | (0xC0U << 16U));
      sum = d;
    } else if (amax >= kMinAmax) {
      inv = 127.0f / amax;
      d = amax * (1.0f / 127.0f);
    }
    q_out[(blk * 16U) + sub] = blk_bad ? 0U : PackS8x4(v0, v1, v2, v3, inv);
    if (sub == 0U) {
      d_out[blk] = d;
      sum_out[blk] = sum;
    }
  }
#else
  (void)x_f32;
  (void)x_bf16;
  (void)x_stride;
  (void)rows;
  (void)k;
  (void)order;
  (void)q_out;
  (void)d_out;
  (void)sum_out;
#endif
}

template <int kBM, int kStages, bool kZeroPoint>
__global__ void __launch_bounds__(kAffI8Threads, kBM == 64 ? 2 : 1)
    AffineSm86Int8DensePipeKernel(const Args a, const std::uint8_t* __restrict__ a_q8,
                                  const float* __restrict__ a_d, const float* __restrict__ a_sum,
                                  const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  constexpr int kMt = (kBM / 2) / 16;         // 2 (BM=64) or 4 (BM=128)
  constexpr int kNt = (kAffI8BN / 4) / 8;     // 4
  extern __shared__ __align__(16) std::uint8_t smem[];
  std::uint8_t* const as_base = smem;
  std::uint8_t* const bc_base = as_base + (kStages * kBM * kAffI8BK);
  auto* const bsc_base = reinterpret_cast<float*>(bc_base + (kStages * kAffI8BN * kAffI8BBytes));
  auto* const bbi_base = bsc_base + (kStages * kAffI8BN);
  auto* const ad_base = bbi_base + (kStages * kAffI8BN);
  auto* const asum_base = ad_base + (kStages * kBM);

  const Operand& w = a.w;
  const std::uint32_t grid_n = gridDim.x;
  const std::uint32_t grid_m = gridDim.y;
  const std::uint32_t linear = (blockIdx.y * grid_n) + blockIdx.x;
  const std::uint32_t tiles_per_group = l2_group * grid_n;
  const std::uint32_t group_id = linear / tiles_per_group;
  const std::uint32_t first_m = group_id * l2_group;
  const std::uint32_t group_m = min(grid_m - first_m, l2_group);
  const std::uint32_t in_group = linear % tiles_per_group;
  const std::uint32_t tile_m = first_m + (in_group % group_m);
  const std::uint32_t tile_n = in_group / group_m;

  const std::uint32_t m0 = tile_m * static_cast<std::uint32_t>(kBM);
  const std::uint32_t n0 = tile_n * static_cast<std::uint32_t>(kAffI8BN);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;
  const std::uint32_t wn = warp_id & 3U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t steps = w.k / kAffI8BK;
  const std::uint32_t groups = w.k / w.group;
  const std::uint64_t zero_row = ((static_cast<std::uint64_t>(groups) * 4U) + 7U) / 8U;
  const std::uint8_t scale_elem = w.scale_type & kAffineScaleElement;
  const std::uint32_t elem_bytes = (scale_elem == 3U) ? 4U : 2U;

  const std::uint32_t ar0 = tid >> 2U;
  const std::uint32_t ac16 = tid & 3U;
  const std::uint32_t br0 = tid >> 1U;
  const std::uint32_t bc16 = tid & 1U;

  const std::uint32_t row_b_base = (wn * 32U) + g;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_c16 = lane >> 4U;
  const std::uint32_t a_swz = (a_row_base >> 1U) & 3U;
  const std::uint32_t b_swz = (row_b_base >> 2U) & 1U;

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kAffI8BK;
    std::uint8_t* const as = as_base + (stage * kBM * kAffI8BK);
    std::uint8_t* const bc = bc_base + (stage * kAffI8BN * kAffI8BBytes);
#pragma unroll
    for (int i = 0; i < kBM / 64; ++i) {
      const std::uint32_t r = ar0 + (static_cast<std::uint32_t>(i) * 64U);
      const std::uint32_t swz = ac16 ^ ((r >> 1U) & 3U);
      std::uint8_t* const dst = as + (r * kAffI8BK) + (swz * 16U);
      if (m0 + r < a.rows) {
        Fp8CpAsync16(dst, a_q8 + (static_cast<std::uint64_t>(m0 + r) * w.k) + k0 + (ac16 * 16U));
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
      }
    }
    {
      const std::uint32_t swz = bc16 ^ ((br0 >> 2U) & 1U);
      std::uint8_t* const dst = bc + (br0 * kAffI8BBytes) + (swz * 16U);
      const std::uint32_t bn = n0 + br0;
      if (bn < a.outputs) {
        const std::uint32_t b_row = a.first + bn;
        Fp8CpAsync16(
            dst, w.data + (static_cast<std::uint64_t>(b_row) * w.row_bytes) + (k0 >> 1U) +
                     (bc16 * 16U));
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
      }
    }
    Fp8CpAsyncCommit();
    if (tid < static_cast<std::uint32_t>(kAffI8BN)) {
      float sc = 0.0f;
      float bi = 0.0f;
      const std::uint32_t bn = n0 + tid;
      if (bn < a.outputs) {
        const std::uint32_t b_row = a.first + bn;
        const std::uint32_t grp = k0 / w.group;
        const std::uint64_t sc_off =
            (static_cast<std::uint64_t>(b_row) * w.scale_row_bytes) + (grp * elem_bytes);
        const float rscale = RowScale(w, b_row);
        sc = LoadAffineScaleElem(w.scales + sc_off, scale_elem) * rscale;
        if constexpr (kZeroPoint) {
          std::int32_t z = 8;
          if (w.biases != nullptr) {
            const std::uint8_t* const z_base =
                w.biases + (static_cast<std::uint64_t>(b_row) * zero_row);
            const std::uint32_t zb = Byte(z_base + (grp >> 1U));
            z = static_cast<std::int32_t>((grp & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U));
          }
          bi = sc * static_cast<float>(8 - z);
        } else {
          const float b_raw = (w.biases != nullptr)
                                  ? LoadAffineScaleElem(w.biases + sc_off, scale_elem) * rscale
                                  : 0.0f;
          bi = fmaf(8.0f, sc, b_raw);
        }
      }
      bsc_base[(stage * kAffI8BN) + static_cast<int>(tid)] = sc;
      bbi_base[(stage * kAffI8BN) + static_cast<int>(tid)] = bi;
    } else if (tid < static_cast<std::uint32_t>(kAffI8BN + kBM)) {
      const std::uint32_t r = tid - static_cast<std::uint32_t>(kAffI8BN);
      float d = 0.0f;
      float sm = 0.0f;
      if (m0 + r < a.rows) {
        const std::uint64_t idx = (static_cast<std::uint64_t>(m0 + r) * steps) + st;
        d = __ldg(a_d + idx);
        sm = __ldg(a_sum + idx);
      }
      ad_base[(stage * kBM) + static_cast<int>(r)] = d;
      asum_base[(stage * kBM) + static_cast<int>(r)] = sm;
    }
  };

  float c[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int l = 0; l < 4; ++l) c[mt][nt][l] = 0.0f;

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_loads(static_cast<std::uint32_t>(s), s);
    } else {
      Fp8CpAsyncCommit();
    }
  }

  for (std::uint32_t st = 0; st < steps; ++st) {
    Fp8CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    if (nxt_st < steps) {
      issue_loads(nxt_st, static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages)));
    } else {
      Fp8CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const std::uint8_t* const a_cur = as_base + (cur * kBM * kAffI8BK);
    const std::uint8_t* const bc_cur = bc_base + (cur * kAffI8BN * kAffI8BBytes);

    int acc[kMt][kNt][4];
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
        for (int l = 0; l < 4; ++l) acc[mt][nt][l] = 0;

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const std::uint32_t s_c16 = ((static_cast<std::uint32_t>(kk) * 2U) + lane_c16) ^ a_swz;
      std::uint32_t af[2][4];
      Fp8LdMatrix4(af[0], a_cur + (a_row_base * kAffI8BK) + (s_c16 * 16U));
      std::uint32_t b0[kNt];
      std::uint32_t b1[kNt];
      const std::uint32_t swz_b = static_cast<std::uint32_t>(kk) ^ b_swz;
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t rb = row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
        const std::uint8_t* const bp = bc_cur + (rb * kAffI8BBytes) + (swz_b * 16U) + (q * 2U);
        b0[nt] = UnpackNibbles4S8(*reinterpret_cast<const std::uint16_t*>(bp));
        b1[nt] = UnpackNibbles4S8(*reinterpret_cast<const std::uint16_t*>(bp + 8U));
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          Fp8LdMatrix4(af[(mt + 1) & 1],
                       a_cur +
                           ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kAffI8BK) +
                           (s_c16 * 16U));
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          AffI8MmaS8(acc[mt][nt], af[mt & 1], b0[nt], b1[nt]);
        }
      }
    }

    const float* const bsc_cur = bsc_base + (cur * kAffI8BN);
    const float* const bbi_cur = bbi_base + (cur * kAffI8BN);
    const float* const ad_cur = ad_base + (cur * kBM);
    const float* const asum_cur = asum_base + (cur * kBM);
    float2 bsc[kNt];
    float2 bbi[kNt];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t cl = (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
      bsc[nt] = *reinterpret_cast<const float2*>(bsc_cur + cl);
      bbi[nt] = *reinterpret_cast<const float2*>(bbi_cur + cl);
    }
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t r0 =
          (wm * static_cast<std::uint32_t>(kBM / 2)) + (static_cast<std::uint32_t>(mt) * 16U) + g;
      const float d0 = ad_cur[r0];
      const float d1 = ad_cur[r0 + 8U];
      const float s0 = asum_cur[r0];
      const float s1 = asum_cur[r0 + 8U];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        c[mt][nt][0] = fmaf(__int2float_rn(acc[mt][nt][0]), d0 * bsc[nt].x,
                            fmaf(s0, bbi[nt].x, c[mt][nt][0]));
        c[mt][nt][1] = fmaf(__int2float_rn(acc[mt][nt][1]), d0 * bsc[nt].y,
                            fmaf(s0, bbi[nt].y, c[mt][nt][1]));
        c[mt][nt][2] = fmaf(__int2float_rn(acc[mt][nt][2]), d1 * bsc[nt].x,
                            fmaf(s1, bbi[nt].x, c[mt][nt][2]));
        c[mt][nt][3] = fmaf(__int2float_rn(acc[mt][nt][3]), d1 * bsc[nt].y,
                            fmaf(s1, bbi[nt].y, c[mt][nt][3]));
      }
    }
  }
  Fp8CpAsyncWait<0>();

  auto store_pair = [&](std::uint32_t row_out, std::uint32_t col, float v0, float v1) {
    if (row_out >= a.rows || col >= a.outputs) return;
    if (a.y_bf16 != nullptr) {
      auto* const dst = static_cast<__nv_bfloat16*>(a.y_bf16) +
                        (static_cast<std::uint64_t>(row_out) * a.y_stride) + col;
      if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U)) {
        const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(v0, v1));
        std::uint32_t packed = 0U;
        std::memcpy(&packed, &b2, sizeof(packed));
        *reinterpret_cast<std::uint32_t*>(dst) = packed;
      } else {
        dst[0] = __float2bfloat16(v0);
        if (col + 1U < a.outputs) dst[1] = __float2bfloat16(v1);
      }
    } else {
      float* const dst = a.y + (static_cast<std::uint64_t>(row_out) * a.y_stride) + col;
      if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
      } else {
        dst[0] = v0;
        if (col + 1U < a.outputs) dst[1] = v1;
      }
    }
  };

#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const std::uint32_t col = n0 + (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                               (static_cast<std::uint32_t>(mt) * 16U) + g;
      store_pair(r0, col, c[mt][nt][0], c[mt][nt][1]);
      store_pair(r0 + 8U, col, c[mt][nt][2], c[mt][nt][3]);
    }
  }
#else
  (void)a;
  (void)a_q8;
  (void)a_d;
  (void)a_sum;
  (void)l2_group;
#endif
}

template <int kBM, int kStages, bool kZeroPoint>
bool LaunchAffineInt8PipeInst(const Args& a, const std::uint8_t* a_q8, const float* a_d,
                              const float* a_sum, cudaStream_t s) {
  constexpr std::uint32_t kSmem = AffineInt8PipeSharedBytes<kBM, kStages>();
  if (static_cast<std::uint64_t>(kSmem) > QueryBlockSharedBytes()) {
    return false;
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  const dim3 grid(Blocks(a.outputs, static_cast<std::uint32_t>(kAffI8BN)),
                  Blocks(a.rows, static_cast<std::uint32_t>(kBM)));
  const std::uint32_t l2_group =
      Fp8DensePipeL2Group(device, grid.y, static_cast<std::uint32_t>(kBM), a.w.k);
  AffineSm86Int8DensePipeKernel<kBM, kStages, kZeroPoint>
      <<<grid, kAffI8Threads, kSmem, s>>>(a, a_q8, a_d, a_sum, l2_group);
  return true;
}

}  // namespace

template <int Regions>
std::optional<Status> LaunchNvfp4Sm86VectorCommon(const Args& a, bool atoms, Stream stream) {
  const int arch = QueryDeviceArch();
  if (arch < 80 || arch >= 100 || a.rows < 1U || a.rows > 16U || a.outputs == 0U ||
      (a.w.k % 32U) != 0U ||
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.row_bytes) & 15U) != 0U) {
    return std::nullopt;
  }
  if ((reinterpret_cast<std::uintptr_t>(a.w.scales) & 1U) != 0U) {
    return std::nullopt;
  }
  if constexpr (Regions == 2) {
    if (a.w2.data == nullptr || a.w2.scales == nullptr || a.w2.k != a.w.k ||
        ((reinterpret_cast<std::uintptr_t>(a.w2.data) | a.w2.row_bytes) & 15U) != 0U ||
        (reinterpret_cast<std::uintptr_t>(a.w2.scales) & 1U) != 0U ||
        (a.x2 != nullptr && a.x2 != a.x) || a.glu > 3U) {
      return std::nullopt;
    }
  }
  if (atoms && (a.w.k % (kNvfp4Block * kAtomBlocks)) != 0U) {
    return std::nullopt;
  }
  bool can_stage_atoms =
      atoms && (a.outputs % kStagedRows) == 0U && (a.first % kStagedRows) == 0U &&
      (reinterpret_cast<std::uintptr_t>(a.w.scales) & 15U) == 0U;
  if constexpr (Regions == 2) {
    can_stage_atoms = can_stage_atoms && (a.first2 % kStagedRows) == 0U &&
                      (reinterpret_cast<std::uintptr_t>(a.w2.scales) & 15U) == 0U;
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint64_t block_smem_limit = QueryBlockSharedBytes();
  const std::uint64_t smem_limit = std::min(block_smem_limit, kSm86MaxStagedScaleBytes);
  const int sms = std::max(QueryDeviceSms(), 1);
  const auto scale_bytes_for = [&](int span) -> std::uint64_t {
    return static_cast<std::uint64_t>(Regions) *
           (((static_cast<std::uint64_t>(4 * span) * (a.w.k / kNvfp4Block)) + 15U) &
            ~std::uint64_t{15U});
  };
  const Nvfp4ScaleMode unstaged_mode =
      atoms ? Nvfp4ScaleMode::kAtomsUnstaged : Nvfp4ScaleMode::kSplit;
  const auto mode_for = [&](int span, std::uint64_t extra_smem) -> Nvfp4ScaleMode {
    const std::uint64_t sb = scale_bytes_for(span);
    return (can_stage_atoms && sb <= smem_limit && (sb + extra_smem) <= block_smem_limit)
               ? Nvfp4ScaleMode::kAtomsStaged
               : unstaged_mode;
  };
  const auto launch_mode = [&]<int Cols, int Outs, int Warps>(const Args& args) -> Status {
    const std::uint64_t extra = (Cols == 4) ? kCoopXBytes : 0U;
    const Nvfp4ScaleMode mode = mode_for((Warps / 4) * Outs, extra);
    if (mode == Nvfp4ScaleMode::kAtomsStaged) {
      return LaunchNvfp4Sm86Inst<Nvfp4ScaleMode::kAtomsStaged, Cols, Outs, Warps, Regions>(args, s);
    }
    if (mode == Nvfp4ScaleMode::kAtomsUnstaged) {
      return LaunchNvfp4Sm86Inst<Nvfp4ScaleMode::kAtomsUnstaged, Cols, Outs, Warps, Regions>(args,
                                                                                             s);
    }
    return LaunchNvfp4Sm86Inst<Nvfp4ScaleMode::kSplit, Cols, Outs, Warps, Regions>(args, s);
  };

  if (a.rows >= 2U && a.vector_path == VectorPath::kAutoRows && (a.w.k % 128U) == 0U) {
    for (std::uint32_t r0 = 0U; r0 < a.rows; r0 += 8U) {
      Args chunk = a;
      chunk.rows = std::min(8U, a.rows - r0);
      chunk.x = a.x + (static_cast<std::uint64_t>(r0) * a.x_stride);
      chunk.y = a.y + (static_cast<std::uint64_t>(r0) * a.y_stride);
      if (a.c != nullptr) {
        chunk.c = a.c + (static_cast<std::uint64_t>(r0) * a.c_stride);
      }
      Status st = atoms ? LaunchNvfp4Sm86SmallMMmaChunk<true, Regions>(chunk, sms, s)
                        : LaunchNvfp4Sm86SmallMMmaChunk<false, Regions>(chunk, sms, s);
      if (!st) return st;
    }
    return Status{};
  }
  if (a.rows == 1U) {
    if constexpr (Regions == 1) {
      if (Blocks(a.outputs, 32U) >= static_cast<std::uint32_t>(sms)) {
        return launch_mode.template operator()<1, 4, 8>(a);
      }
      if (Blocks(a.outputs, 16U) >= static_cast<std::uint32_t>(sms)) {
        return launch_mode.template operator()<1, 4, 4>(a);
      }
      if (Blocks(a.outputs, 8U) >= static_cast<std::uint32_t>(sms)) {
        return launch_mode.template operator()<1, 2, 4>(a);
      }
      return launch_mode.template operator()<1, 1, 4>(a);
    } else {
      if (Blocks(a.outputs, 16U) >= static_cast<std::uint32_t>(sms)) {
        return launch_mode.template operator()<1, 2, 8>(a);
      }
      if (Blocks(a.outputs, 8U) >= static_cast<std::uint32_t>(sms)) {
        return launch_mode.template operator()<1, 2, 4>(a);
      }
      return launch_mode.template operator()<1, 1, 4>(a);
    }
  }
  if (a.rows == 2U) {
    if constexpr (Regions == 1) {
      if (Blocks(a.outputs, 16U) >= static_cast<std::uint32_t>(sms * 2)) {
        return launch_mode.template operator()<2, 4, 4>(a);
      }
      if (Blocks(a.outputs, 8U) >= static_cast<std::uint32_t>(sms)) {
        return launch_mode.template operator()<2, 2, 4>(a);
      }
      return launch_mode.template operator()<2, 1, 4>(a);
    } else {
      if (Blocks(a.outputs, 8U) >= static_cast<std::uint32_t>(sms)) {
        return launch_mode.template operator()<2, 2, 4>(a);
      }
      return launch_mode.template operator()<2, 1, 4>(a);
    }
  }
  // At Cols=4 (CoopX), handle rows 3..16 in 4-row chunks with identical per-row
  // K-reduction order so every row in 1..16 is bit-for-bit D-092 row-invariant.
  if (kCoopXBytes > block_smem_limit) return std::nullopt;
  for (std::uint32_t r0 = 0; r0 < a.rows; r0 += 4U) {
    Args chunk = a;
    chunk.rows = std::min(4U, a.rows - r0);
    chunk.x = a.x + (static_cast<std::uint64_t>(r0) * a.x_stride);
    chunk.y = a.y + (static_cast<std::uint64_t>(r0) * a.y_stride);
    if (a.c != nullptr) {
      chunk.c = a.c + (static_cast<std::uint64_t>(r0) * a.c_stride);
    }
    Status st = [&]() -> Status {
      if constexpr (Regions == 1) {
        if (Blocks(a.outputs, 32U) >= static_cast<std::uint32_t>(sms)) {
          return launch_mode.template operator()<4, 4, 8>(chunk);
        }
        if (Blocks(a.outputs, 16U) >= static_cast<std::uint32_t>(sms * 2)) {
          return launch_mode.template operator()<4, 4, 4>(chunk);
        }
        if (Blocks(a.outputs, 8U) >= static_cast<std::uint32_t>(sms)) {
          return launch_mode.template operator()<4, 2, 4>(chunk);
        }
        return launch_mode.template operator()<4, 1, 4>(chunk);
      } else {
        if (Blocks(a.outputs, 16U) >= static_cast<std::uint32_t>(sms)) {
          return launch_mode.template operator()<4, 2, 8>(chunk);
        }
        if (Blocks(a.outputs, 8U) >= static_cast<std::uint32_t>(sms)) {
          return launch_mode.template operator()<4, 2, 4>(chunk);
        }
        return launch_mode.template operator()<4, 1, 4>(chunk);
      }
    }();
    if (!st) return st;
  }
  return Status{};
}

std::optional<Status> TryLaunchNvfp4Sm86Vector(const Args& a, bool atoms, Stream stream) {
  return LaunchNvfp4Sm86VectorCommon<1>(a, atoms, stream);
}

std::optional<Status> TryLaunchNvfp4Sm86VectorGlu(const Args& a, bool atoms, Stream stream) {
  return LaunchNvfp4Sm86VectorCommon<2>(a, atoms, stream);
}

inline bool Nvfp4Int8ImageSupported() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return false;
  static std::atomic<int> supported[64] = {};
  int v = supported[device].load(std::memory_order_relaxed);
  if (v == 0) {
    const bool ok =
        KernelImageVersionInRange(QuantizeNvfp4Int8Kernel<false>, 80, 100) &&
        KernelImageVersionInRange(
            Nvfp4Sm86Int8DensePipeKernel<kNvInt8BMSmall, kNvInt8BN, 2, false, false>, 80, 100) &&
        KernelImageVersionInRange(
            Nvfp4Sm86Int8DensePipeKernel<kNvInt8BMSmall, kNvInt8BN, 2, false, true>, 80, 100);
    v = ok ? 1 : -1;
    supported[device].store(v, std::memory_order_relaxed);
  }
  return v > 0;
}

bool Fp8MmaImageSupported() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return false;
  static std::atomic<int> supported[64] = {};
  int v = supported[device].load(std::memory_order_relaxed);
  if (v == 0) {
    const bool ok =
        KernelImageVersionInRange(QuantizeFp8MmaInputKernel<false>, 89, 10000) &&
        KernelImageVersionInRange(QuantizeFp8MmaInputKernel<true>, 89, 10000) &&
        KernelImageVersionInRange(Fp8MmaDensePipeKernel<kFp8PipeBMSmall, 2, false>, 89, 10000) &&
        KernelImageVersionInRange(Fp8MmaDensePipeGluKernel<2, false>, 89, 10000);
    v = ok ? 1 : -1;
    supported[device].store(v, std::memory_order_relaxed);
  }
  return v > 0;
}

std::optional<Status> TryLaunchNvfp4Sm86Int8Pipe(const Args& a, bool atoms, Stream stream) {
  if (!Nvfp4Int8ImageSupported() || a.rows == 0U || a.outputs == 0U ||
      a.w.k == 0U || (a.w.k % kNvInt8BK) != 0U || a.prepared == nullptr || a.c != nullptr ||
      a.relu2 || (a.x == nullptr && a.x_bf16 == nullptr) ||
      (a.y == nullptr && a.y_bf16 == nullptr) ||
      ((reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) != 0U) ||
      QueryBlockSharedBytes() < Nvfp4Int8PipeSharedBytes<kNvInt8BMSmall, kNvInt8BN, 2>()) {
    return std::nullopt;
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint64_t q_bytes =
      ((static_cast<std::uint64_t>(a.rows) * a.w.k + 255U) / 256U) * 256U;
  auto* const q_buf = static_cast<std::uint8_t*>(a.prepared);
  auto* const d_buf = reinterpret_cast<float*>(q_buf + q_bytes);

  const std::uint64_t total_blocks = static_cast<std::uint64_t>(a.rows) * (a.w.k >> 6U);
  const auto q_grid =
      static_cast<unsigned>(std::min<std::uint64_t>((total_blocks + 15U) / 16U, 65535U));
  if (a.x_bf16 != nullptr) {
    QuantizeNvfp4Int8Kernel<true><<<q_grid, 256, 0, s>>>(
        nullptr, static_cast<const __nv_bfloat16*>(a.x_bf16), a.x_stride, a.rows, a.w.k,
        reinterpret_cast<std::uint32_t*>(q_buf), d_buf);
  } else {
    QuantizeNvfp4Int8Kernel<false><<<q_grid, 256, 0, s>>>(
        a.x, nullptr, a.x_stride, a.rows, a.w.k, reinterpret_cast<std::uint32_t*>(q_buf), d_buf);
  }
  return atoms ? LaunchNvfp4Int8PipeKind<true, false>(a, q_buf, d_buf, s)
               : LaunchNvfp4Int8PipeKind<false, false>(a, q_buf, d_buf, s);
}

std::optional<Status> TryLaunchNvfp4Sm86Int8PipeGlu(const Args& a, bool atoms, Stream stream) {
  if (!Nvfp4Int8ImageSupported() || a.rows == 0U || a.outputs == 0U ||
      a.w.k == 0U || a.w2.k != a.w.k || (a.w.k % kNvInt8BK) != 0U || a.prepared == nullptr ||
      a.c != nullptr || a.relu2 || a.w2.data == nullptr || a.w2.scales == nullptr || a.glu > 3U ||
      (a.x == nullptr && a.x_bf16 == nullptr) || (a.y == nullptr && a.y_bf16 == nullptr) ||
      ((reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) != 0U) ||
      QueryBlockSharedBytes() < Nvfp4Int8PipeSharedBytes<kNvInt8BMSmall, kNvInt8BN, 2>()) {
    return std::nullopt;
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint64_t q_bytes =
      ((static_cast<std::uint64_t>(a.rows) * a.w.k + 255U) / 256U) * 256U;
  auto* const q_buf = static_cast<std::uint8_t*>(a.prepared);
  auto* const d_buf = reinterpret_cast<float*>(q_buf + q_bytes);

  const std::uint64_t total_blocks = static_cast<std::uint64_t>(a.rows) * (a.w.k >> 6U);
  const auto q_grid =
      static_cast<unsigned>(std::min<std::uint64_t>((total_blocks + 15U) / 16U, 65535U));
  if (a.x_bf16 != nullptr) {
    QuantizeNvfp4Int8Kernel<true><<<q_grid, 256, 0, s>>>(
        nullptr, static_cast<const __nv_bfloat16*>(a.x_bf16), a.x_stride, a.rows, a.w.k,
        reinterpret_cast<std::uint32_t*>(q_buf), d_buf);
  } else {
    QuantizeNvfp4Int8Kernel<false><<<q_grid, 256, 0, s>>>(
        a.x, nullptr, a.x_stride, a.rows, a.w.k, reinterpret_cast<std::uint32_t*>(q_buf), d_buf);
  }
  return atoms ? LaunchNvfp4Int8PipeKind<true, true>(a, q_buf, d_buf, s)
               : LaunchNvfp4Int8PipeKind<false, true>(a, q_buf, d_buf, s);
}

std::optional<Status> TryLaunchNvfp4Bf16Pipe(const Args& a, bool atoms, Stream stream) {
  if (!KernelImageVersionAtLeast(
          Nvfp4Bf16DensePipeKernel<kNvBf16BMSmall, kNvBf16BN, 2, false, true, false>, 80) ||
      a.rows == 0U || a.outputs == 0U || a.w.k == 0U || (a.w.k % kNvBf16BK) != 0U ||
      a.c != nullptr || a.relu2 || (a.x == nullptr && a.x_bf16 == nullptr) ||
      (a.y == nullptr && a.y_bf16 == nullptr) ||
      QueryBlockSharedBytes() < Nvfp4Bf16PipeSharedBytes<kNvBf16BMSmall, kNvBf16BN, 2>()) {
    return std::nullopt;
  }
  const bool bf16_in = a.x_bf16 != nullptr;
  if (bf16_in) {
    if (((reinterpret_cast<std::uintptr_t>(a.x_bf16) & 15U) != 0U) || a.x_stride < a.w.k ||
        (a.x_stride & 7U) != 0U) {
      return std::nullopt;
    }
  } else if (((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U) || a.x_stride < a.w.k ||
             (a.x_stride & 3U) != 0U) {
    return std::nullopt;
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  if (atoms) {
    return bf16_in ? LaunchNvfp4Bf16PipeKind<true, true, false>(a, s)
                   : LaunchNvfp4Bf16PipeKind<true, false, false>(a, s);
  }
  return bf16_in ? LaunchNvfp4Bf16PipeKind<false, true, false>(a, s)
                 : LaunchNvfp4Bf16PipeKind<false, false, false>(a, s);
}

std::optional<Status> TryLaunchNvfp4Bf16PipeGlu(const Args& a, bool atoms, Stream stream) {
  if (!KernelImageVersionAtLeast(
          Nvfp4Bf16DensePipeKernel<kNvBf16BMSmall, kNvBf16BN, 2, false, true, true>, 80) ||
      a.rows == 0U || a.outputs == 0U || a.w.k == 0U || a.w2.k != a.w.k ||
      (a.w.k % kNvBf16BK) != 0U || a.c != nullptr || a.relu2 || a.w2.data == nullptr ||
      a.w2.scales == nullptr || a.glu > 3U || (a.x == nullptr && a.x_bf16 == nullptr) ||
      (a.y == nullptr && a.y_bf16 == nullptr) ||
      QueryBlockSharedBytes() < Nvfp4Bf16PipeSharedBytes<kNvBf16BMSmall, kNvBf16BN, 2>()) {
    return std::nullopt;
  }
  const bool bf16_in = a.x_bf16 != nullptr;
  if (bf16_in) {
    if (((reinterpret_cast<std::uintptr_t>(a.x_bf16) & 15U) != 0U) || a.x_stride < a.w.k ||
        (a.x_stride & 7U) != 0U) {
      return std::nullopt;
    }
  } else if (((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U) || a.x_stride < a.w.k ||
             (a.x_stride & 3U) != 0U) {
    return std::nullopt;
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  if (atoms) {
    return bf16_in ? LaunchNvfp4Bf16PipeKind<true, true, true>(a, s)
                   : LaunchNvfp4Bf16PipeKind<true, false, true>(a, s);
  }
  return bf16_in ? LaunchNvfp4Bf16PipeKind<false, true, true>(a, s)
                 : LaunchNvfp4Bf16PipeKind<false, false, true>(a, s);
}

template <int Regions>
std::optional<Status> LaunchFp8Sm86VectorCommon(const Args& a, Stream stream) {
  const int arch = QueryDeviceArch();
  if (arch < 80 || arch >= 90 || a.rows < 1U || a.rows > 16U || a.outputs == 0U ||
      (a.w.k % kSegment) != 0U ||
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.k) & 15U) != 0U) {
    return std::nullopt;
  }
  const std::uint32_t per_projection = a.w.rows_per_scale;
  const std::uint32_t block_rows = a.w.scale_row_bytes;
  const std::uint32_t block_cols = a.w.pad;
  const bool per_tensor = (per_projection == block_rows && block_cols >= a.w.k);
  const bool block128 = (!per_tensor && block_rows == 128U && block_cols == 128U &&
                         (per_projection & 127U) == 0U && (a.w.k & 127U) == 0U &&
                         (a.first & 3U) == 0U);
  if (!per_tensor && !block128) return std::nullopt;
  if constexpr (Regions == 2) {
    if (a.w2.data == nullptr || a.w2.scales == nullptr || a.w2.k != a.w.k ||
        (reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) != 0U ||
        a.w2.rows_per_scale != per_projection || a.w2.scale_row_bytes != block_rows ||
        a.w2.pad != block_cols || (block128 && (a.first2 & 3U) != 0U) ||
        (a.x2 != nullptr && a.x2 != a.x) || a.glu > 3U) {
      return std::nullopt;
    }
  }

  auto* const s = static_cast<cudaStream_t>(stream);
  const int sms = std::max(QueryDeviceSms(), 1);
  const auto launch_pt = [&]<int Cols, int Outs, int Warps>(const Args& args) -> Status {
    return per_tensor ? LaunchFp8Sm86VecInst<true, Cols, Outs, Warps, Regions>(args, s)
                      : LaunchFp8Sm86VecInst<false, Cols, Outs, Warps, Regions>(args, s);
  };

  if (a.rows == 1U) {
    if (Blocks(a.outputs, 8U) >= static_cast<std::uint32_t>(sms * 4)) {
      return launch_pt.template operator()<1, 2, 4>(a);
    }
    if (Blocks(a.outputs, 4U) >= static_cast<std::uint32_t>(sms * 2)) {
      return launch_pt.template operator()<1, 2, 2>(a);
    }
    return launch_pt.template operator()<1, 1, 4>(a);
  }
  if (a.rows == 2U) {
    if (Blocks(a.outputs, 8U) < static_cast<std::uint32_t>(sms * 2)) {
      return launch_pt.template operator()<2, 2, 2>(a);
    }
    return launch_pt.template operator()<2, 2, 4>(a);
  }
  const bool narrow =
      Blocks(a.outputs, Regions == 1 ? 16U : 8U) < static_cast<std::uint32_t>(sms * 2);
  const bool mid_occ =
      Regions == 1 && Blocks(a.outputs, 16U) < static_cast<std::uint32_t>(sms * 4);
  for (std::uint32_t r0 = 0; r0 < a.rows; r0 += 4U) {
    Args chunk = a;
    chunk.rows = std::min(4U, a.rows - r0);
    chunk.x = a.x + (static_cast<std::uint64_t>(r0) * a.x_stride);
    chunk.y = a.y + (static_cast<std::uint64_t>(r0) * a.y_stride);
    if (a.c != nullptr) {
      chunk.c = a.c + (static_cast<std::uint64_t>(r0) * a.c_stride);
    }
    Status st = [&]() -> Status {
      if constexpr (Regions == 1) {
        if (narrow) return launch_pt.template operator()<4, 2, 2>(chunk);
        if (mid_occ) return launch_pt.template operator()<4, 2, 4>(chunk);
        return launch_pt.template operator()<4, 4, 4>(chunk);
      } else {
        return narrow ? launch_pt.template operator()<4, 2, 2>(chunk)
                      : launch_pt.template operator()<4, 2, 4>(chunk);
      }
    }();
    if (!st) return st;
  }
  return Status{};
}

std::optional<Status> TryLaunchFp8Sm86Vector(const Args& a, Stream stream) {
  return LaunchFp8Sm86VectorCommon<1>(a, stream);
}

std::optional<Status> TryLaunchFp8Sm86VectorGlu(const Args& a, Stream stream) {
  return LaunchFp8Sm86VectorCommon<2>(a, stream);
}

std::optional<Status> TryLaunchFp8Sm86Matrix(const Args& a, Stream stream) {
  const int arch = QueryDeviceArch();
  if (arch < 80 || arch >= 90 || a.rows < 17U || a.outputs == 0U || a.c != nullptr || a.relu2 ||
      a.x == nullptr || a.y == nullptr || (a.w.k % kFp8PipeBK) != 0U ||
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.k) & 15U) != 0U) {
    return std::nullopt;
  }
  const std::uint32_t per_projection = a.w.rows_per_scale;
  const std::uint32_t block_rows = a.w.scale_row_bytes;
  const std::uint32_t block_cols = a.w.pad;
  const bool per_tensor = (per_projection == block_rows && block_cols >= a.w.k);
  const bool block128 = (!per_tensor && block_rows == 128U && block_cols == 128U &&
                         (per_projection & 127U) == 0U && (a.w.k & 127U) == 0U &&
                         (a.first & 3U) == 0U);
  if (!per_tensor && !block128) return std::nullopt;

  auto* const s = static_cast<cudaStream_t>(stream);
  // Overlapped F32->FP16 A + cp.async B + FP16-accum MMA (K=128 scale flush):
  // BM=64 (2 CTAs/SM) for small M <= 256, BM=128 (higher arithmetic intensity)
  // for large prefill M > 256.
  if (a.rows <= 256U) {
    if (per_tensor) {
      if (LaunchFp8Sm86PipeInst<kFp8PipeBMSmall, 2, true>(a, s)) {
        return Launched("llmp.decode.matrix");
      }
    } else {
      if (LaunchFp8Sm86PipeInst<kFp8PipeBMSmall, 2, false>(a, s)) {
        return Launched("llmp.decode.matrix");
      }
    }
  }
  if (per_tensor) {
    if (LaunchFp8Sm86PipeInst<kFp8PipeBM, 2, true>(a, s) ||
        LaunchFp8Sm86PipeInst<kFp8PipeBMSmall, 2, true>(a, s)) {
      return Launched("llmp.decode.matrix");
    }
  } else {
    if (LaunchFp8Sm86PipeInst<kFp8PipeBM, 2, false>(a, s) ||
        LaunchFp8Sm86PipeInst<kFp8PipeBMSmall, 2, false>(a, s)) {
      return Launched("llmp.decode.matrix");
    }
  }
  return std::nullopt;
}

std::optional<Status> TryLaunchFp8Sm86DequantGemm(const Args& a, Stream stream) {
  const int arch = QueryDeviceArch();
  const bool bf16_in = a.x_bf16 != nullptr;
  if (arch < 80 || a.rows < 17U || a.outputs == 0U || a.c != nullptr || a.relu2 ||
      a.y == nullptr || (a.w.k % kFp8PipeBK) != 0U ||
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.k) & 15U) != 0U) {
    return std::nullopt;
  }
  if (bf16_in) {
    if (((reinterpret_cast<std::uintptr_t>(a.x_bf16) & 15U) != 0U) || a.x_stride < a.w.k ||
        (a.x_stride & 7U) != 0U) {
      return std::nullopt;
    }
  } else if (a.x == nullptr || a.prepared == nullptr ||
             ((reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) != 0U)) {
    return std::nullopt;
  }
  const std::uint32_t per_projection = a.w.rows_per_scale;
  const std::uint32_t block_rows = a.w.scale_row_bytes;
  const std::uint32_t block_cols = a.w.pad;
  const bool per_tensor = (per_projection == block_rows && block_cols >= a.w.k);
  const bool block128 = (!per_tensor && block_rows == 128U && block_cols == 128U &&
                         (per_projection & 127U) == 0U && (a.w.k & 127U) == 0U &&
                         (a.first & 3U) == 0U);
  if (!per_tensor && !block128) return std::nullopt;

  const std::uint64_t bf16_bytes =
      ((static_cast<std::uint64_t>(a.rows) * a.w.k * sizeof(__nv_bfloat16) + 255U) / 256U) * 256U;
  if ((!bf16_in && a.prepared_bytes < bf16_bytes) ||
      QueryBlockSharedBytes() < Fp8DensePipePreconvSharedBytes<kFp8PipeBMSmall, 2>()) {
    return std::nullopt;
  }

  auto* const s = static_cast<cudaStream_t>(stream);
  const __nv_bfloat16* a_bf16 = nullptr;
  std::uint64_t a_stride = a.w.k;
  if (bf16_in) {
    a_bf16 = static_cast<const __nv_bfloat16*>(a.x_bf16);
    a_stride = a.x_stride;
  } else {
    auto* const dst_bf16 = static_cast<__nv_bfloat16*>(a.prepared);
    const std::uint64_t total_blocks = static_cast<std::uint64_t>(a.rows) * (a.w.k >> 6U);
    const auto c_grid =
        static_cast<unsigned>(std::min<std::uint64_t>((total_blocks + 15U) / 16U, 65535U));
    ConvertFp8Sm86Bf16InputKernel<<<c_grid, 256, 0, s>>>(a.x, a.x_stride, a.rows, a.w.k, dst_bf16);
    a_bf16 = dst_bf16;
  }

  const std::uint32_t sms = static_cast<std::uint32_t>(std::max(QueryDeviceSms(), 1));
  const std::uint32_t tiles128 = Blocks(a.rows, kFp8PipeBM) * Blocks(a.outputs, kFp8PipeBN);
  if (a.rows <= 256U || tiles128 < sms * 2U) {
    if (per_tensor) {
      if (LaunchFp8Sm86PreconvInst<kFp8PipeBMSmall, 2, true>(a, a_bf16, a_stride, s)) {
        return Launched("llmp.decode.fp8_sm86_preconv");
      }
    } else {
      if (LaunchFp8Sm86PreconvInst<kFp8PipeBMSmall, 2, false>(a, a_bf16, a_stride, s)) {
        return Launched("llmp.decode.fp8_sm86_preconv");
      }
    }
  }
  if (per_tensor) {
    if (LaunchFp8Sm86PreconvInst<kFp8PipeBM, 3, true>(a, a_bf16, a_stride, s) ||
        LaunchFp8Sm86PreconvInst<kFp8PipeBM, 2, true>(a, a_bf16, a_stride, s) ||
        LaunchFp8Sm86PreconvInst<kFp8PipeBMSmall, 2, true>(a, a_bf16, a_stride, s)) {
      return Launched("llmp.decode.fp8_sm86_preconv");
    }
  } else {
    if (LaunchFp8Sm86PreconvInst<kFp8PipeBM, 3, false>(a, a_bf16, a_stride, s) ||
        LaunchFp8Sm86PreconvInst<kFp8PipeBM, 2, false>(a, a_bf16, a_stride, s) ||
        LaunchFp8Sm86PreconvInst<kFp8PipeBMSmall, 2, false>(a, a_bf16, a_stride, s)) {
      return Launched("llmp.decode.fp8_sm86_preconv");
    }
  }
  return std::nullopt;
}

std::optional<Status> TryLaunchFp8Sm86DequantGemmGlu(const Args& a, Stream stream) {
  const int arch = QueryDeviceArch();
  const bool bf16_in = a.x_bf16 != nullptr;
  if (arch < 80 || a.rows < 17U || a.outputs == 0U || a.y == nullptr || a.w2.data == nullptr ||
      a.w2.scales == nullptr || a.w2.k != a.w.k || a.glu > 3U || (a.w.k % kFp8PipeBK) != 0U ||
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | reinterpret_cast<std::uintptr_t>(a.w2.data) |
        a.w.k) &
       15U) != 0U) {
    return std::nullopt;
  }
  if (bf16_in) {
    if (((reinterpret_cast<std::uintptr_t>(a.x_bf16) & 15U) != 0U) || a.x_stride < a.w.k ||
        (a.x_stride & 7U) != 0U) {
      return std::nullopt;
    }
  } else if (a.x == nullptr || a.prepared == nullptr ||
             ((reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) != 0U)) {
    return std::nullopt;
  }
  const std::uint32_t per_projection = a.w.rows_per_scale;
  const std::uint32_t block_rows = a.w.scale_row_bytes;
  const std::uint32_t block_cols = a.w.pad;
  const bool per_tensor = (per_projection == block_rows && block_cols >= a.w.k);
  const bool block128 = (!per_tensor && block_rows == 128U && block_cols == 128U &&
                         (per_projection & 127U) == 0U && (a.w.k & 127U) == 0U &&
                         (a.first & 3U) == 0U && (a.first2 & 3U) == 0U);
  if (!per_tensor && !block128) return std::nullopt;
  if (a.w2.rows_per_scale != per_projection || a.w2.scale_row_bytes != block_rows ||
      a.w2.pad != block_cols) {
    return std::nullopt;
  }
  const std::uint64_t bf16_bytes =
      ((static_cast<std::uint64_t>(a.rows) * a.w.k * sizeof(__nv_bfloat16) + 255U) / 256U) * 256U;
  if ((!bf16_in && a.prepared_bytes < bf16_bytes) ||
      QueryBlockSharedBytes() < Fp8DensePipeGluSharedBytes<2>()) {
    return std::nullopt;
  }

  auto* const s = static_cast<cudaStream_t>(stream);
  const __nv_bfloat16* a_bf16 = nullptr;
  std::uint64_t a_stride = a.w.k;
  if (bf16_in) {
    a_bf16 = static_cast<const __nv_bfloat16*>(a.x_bf16);
    a_stride = a.x_stride;
  } else {
    auto* const dst_bf16 = static_cast<__nv_bfloat16*>(a.prepared);
    const std::uint64_t total_blocks = static_cast<std::uint64_t>(a.rows) * (a.w.k >> 6U);
    const auto c_grid =
        static_cast<unsigned>(std::min<std::uint64_t>((total_blocks + 15U) / 16U, 65535U));
    ConvertFp8Sm86Bf16InputKernel<<<c_grid, 256, 0, s>>>(a.x, a.x_stride, a.rows, a.w.k, dst_bf16);
    a_bf16 = dst_bf16;
  }
  if (per_tensor) {
    if (LaunchFp8Sm86GluInst<2, true>(a, a_bf16, a_stride, s)) {
      return Launched("llmp.decode.fp8_sm86_glu");
    }
  } else {
    if (LaunchFp8Sm86GluInst<2, false>(a, a_bf16, a_stride, s)) {
      return Launched("llmp.decode.fp8_sm86_glu");
    }
  }
  return std::nullopt;
}

std::optional<Status> TryLaunchFp8MmaDequantGemm(const Args& a, Stream stream) {
  const bool bf16_in = a.x_bf16 != nullptr;
  if (!Fp8MmaImageSupported() || a.rows < 17U || a.outputs == 0U || a.c != nullptr || a.relu2 ||
      a.y == nullptr || a.prepared == nullptr || (a.w.k & 127U) != 0U ||
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.k) & 15U) != 0U ||
      ((reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) != 0U)) {
    return std::nullopt;
  }
  if (bf16_in) {
    if (((reinterpret_cast<std::uintptr_t>(a.x_bf16) & 15U) != 0U) || a.x_stride < a.w.k ||
        (a.x_stride & 7U) != 0U) {
      return std::nullopt;
    }
  } else if (a.x == nullptr || ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U) ||
             a.x_stride < a.w.k || (a.x_stride & 3U) != 0U) {
    return std::nullopt;
  }
  const std::uint32_t per_projection = a.w.rows_per_scale;
  const std::uint32_t block_rows = a.w.scale_row_bytes;
  const std::uint32_t block_cols = a.w.pad;
  const bool per_tensor = (per_projection == block_rows && block_cols >= a.w.k);
  const bool block128 = (!per_tensor && block_rows == 128U && block_cols == 128U &&
                         (per_projection & 127U) == 0U && (a.w.k & 127U) == 0U &&
                         (a.first & 3U) == 0U);
  if (!per_tensor && !block128) return std::nullopt;

  const std::uint64_t q_bytes =
      ((static_cast<std::uint64_t>(a.rows) * a.w.k + 255U) / 256U) * 256U;
  const std::uint64_t sc_bytes =
      static_cast<std::uint64_t>(a.rows) * (a.w.k >> 7U) * sizeof(float);
  if (a.prepared_bytes < q_bytes + sc_bytes ||
      QueryBlockSharedBytes() < Fp8MmaDensePipeSharedBytes<kFp8PipeBMSmall, 2>()) {
    return std::nullopt;
  }

  auto* const s = static_cast<cudaStream_t>(stream);
  auto* const a_q = static_cast<std::uint8_t*>(a.prepared);
  auto* const a_sc = reinterpret_cast<float*>(a_q + q_bytes);

  const std::uint64_t total_groups = static_cast<std::uint64_t>(a.rows) * (a.w.k >> 7U);
  const auto q_grid =
      static_cast<unsigned>(std::min<std::uint64_t>((total_groups + 7U) / 8U, 65535U));
  if (bf16_in) {
    QuantizeFp8MmaInputKernel<true><<<q_grid, 256, 0, s>>>(
        nullptr, static_cast<const __nv_bfloat16*>(a.x_bf16), a.x_stride, a.rows, a.w.k, a_q, a_sc);
  } else {
    QuantizeFp8MmaInputKernel<false><<<q_grid, 256, 0, s>>>(
        a.x, nullptr, a.x_stride, a.rows, a.w.k, a_q, a_sc);
  }

  const std::uint32_t sms = static_cast<std::uint32_t>(std::max(QueryDeviceSms(), 1));
  const std::uint32_t tiles128 = Blocks(a.rows, kFp8PipeBM) * Blocks(a.outputs, kFp8PipeBN);
  // Prefer 2 CTAs/SM (BM=64, 118 regs, 38.25 KiB SMEM) up to moderate M or when
  // 128x128 tiles under-fill 4 waves/SM; use BM=128 for large M with full waves.
  if (a.rows <= 512U || tiles128 < sms * 4U) {
    if (per_tensor) {
      if (LaunchFp8MmaPipeInst<kFp8PipeBMSmall, 3, true>(a, a_q, a_sc, s) ||
          LaunchFp8MmaPipeInst<kFp8PipeBMSmall, 2, true>(a, a_q, a_sc, s)) {
        return Launched("llmp.decode.fp8_mma_pipe");
      }
    } else {
      if (LaunchFp8MmaPipeInst<kFp8PipeBMSmall, 3, false>(a, a_q, a_sc, s) ||
          LaunchFp8MmaPipeInst<kFp8PipeBMSmall, 2, false>(a, a_q, a_sc, s)) {
        return Launched("llmp.decode.fp8_mma_pipe");
      }
    }
  }
  if (per_tensor) {
    if (LaunchFp8MmaPipeInst<kFp8PipeBM, 3, true>(a, a_q, a_sc, s) ||
        LaunchFp8MmaPipeInst<kFp8PipeBM, 2, true>(a, a_q, a_sc, s) ||
        LaunchFp8MmaPipeInst<kFp8PipeBMSmall, 3, true>(a, a_q, a_sc, s) ||
        LaunchFp8MmaPipeInst<kFp8PipeBMSmall, 2, true>(a, a_q, a_sc, s)) {
      return Launched("llmp.decode.fp8_mma_pipe");
    }
  } else {
    if (LaunchFp8MmaPipeInst<kFp8PipeBM, 3, false>(a, a_q, a_sc, s) ||
        LaunchFp8MmaPipeInst<kFp8PipeBM, 2, false>(a, a_q, a_sc, s) ||
        LaunchFp8MmaPipeInst<kFp8PipeBMSmall, 3, false>(a, a_q, a_sc, s) ||
        LaunchFp8MmaPipeInst<kFp8PipeBMSmall, 2, false>(a, a_q, a_sc, s)) {
      return Launched("llmp.decode.fp8_mma_pipe");
    }
  }
  return std::nullopt;
}

std::optional<Status> TryLaunchFp8MmaDequantGemmGlu(const Args& a, Stream stream) {
  const bool bf16_in = a.x_bf16 != nullptr;
  if (!Fp8MmaImageSupported() || a.rows < 17U || a.outputs == 0U ||
      a.y == nullptr || a.prepared == nullptr || a.w2.data == nullptr || a.w2.scales == nullptr ||
      a.w2.k != a.w.k || a.glu > 3U || (a.w.k & 127U) != 0U ||
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | reinterpret_cast<std::uintptr_t>(a.w2.data) |
        a.w.k) &
       15U) != 0U ||
      ((reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) != 0U)) {
    return std::nullopt;
  }
  if (bf16_in) {
    if (((reinterpret_cast<std::uintptr_t>(a.x_bf16) & 15U) != 0U) || a.x_stride < a.w.k ||
        (a.x_stride & 7U) != 0U) {
      return std::nullopt;
    }
  } else if (a.x == nullptr || ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U) ||
             a.x_stride < a.w.k || (a.x_stride & 3U) != 0U) {
    return std::nullopt;
  }
  const std::uint32_t per_projection = a.w.rows_per_scale;
  const std::uint32_t block_rows = a.w.scale_row_bytes;
  const std::uint32_t block_cols = a.w.pad;
  const bool per_tensor = (per_projection == block_rows && block_cols >= a.w.k);
  const bool block128 = (!per_tensor && block_rows == 128U && block_cols == 128U &&
                         (per_projection & 127U) == 0U && (a.w.k & 127U) == 0U &&
                         (a.first & 3U) == 0U && (a.first2 & 3U) == 0U);
  if (!per_tensor && !block128) return std::nullopt;
  if (a.w2.rows_per_scale != per_projection || a.w2.scale_row_bytes != block_rows ||
      a.w2.pad != block_cols) {
    return std::nullopt;
  }
  const std::uint64_t q_bytes =
      ((static_cast<std::uint64_t>(a.rows) * a.w.k + 255U) / 256U) * 256U;
  const std::uint64_t sc_bytes =
      static_cast<std::uint64_t>(a.rows) * (a.w.k >> 7U) * sizeof(float);
  if (a.prepared_bytes < q_bytes + sc_bytes ||
      QueryBlockSharedBytes() < Fp8MmaDensePipeGluSharedBytes<2>()) {
    return std::nullopt;
  }

  auto* const s = static_cast<cudaStream_t>(stream);
  auto* const a_q = static_cast<std::uint8_t*>(a.prepared);
  auto* const a_sc = reinterpret_cast<float*>(a_q + q_bytes);
  const std::uint64_t total_groups = static_cast<std::uint64_t>(a.rows) * (a.w.k >> 7U);
  const auto q_grid =
      static_cast<unsigned>(std::min<std::uint64_t>((total_groups + 7U) / 8U, 65535U));
  if (bf16_in) {
    QuantizeFp8MmaInputKernel<true><<<q_grid, 256, 0, s>>>(
        nullptr, static_cast<const __nv_bfloat16*>(a.x_bf16), a.x_stride, a.rows, a.w.k, a_q, a_sc);
  } else {
    QuantizeFp8MmaInputKernel<false><<<q_grid, 256, 0, s>>>(
        a.x, nullptr, a.x_stride, a.rows, a.w.k, a_q, a_sc);
  }

  if (per_tensor) {
    if (LaunchFp8MmaGluInst<3, true>(a, a_q, a_sc, s) ||
        LaunchFp8MmaGluInst<2, true>(a, a_q, a_sc, s)) {
      return Launched("llmp.decode.fp8_mma_glu");
    }
  } else {
    if (LaunchFp8MmaGluInst<3, false>(a, a_q, a_sc, s) ||
        LaunchFp8MmaGluInst<2, false>(a, a_q, a_sc, s)) {
      return Launched("llmp.decode.fp8_mma_glu");
    }
  }
  return std::nullopt;
}

std::optional<Status> TryLaunchAffineSm86Int8Pipe(const Args& a, Stream stream) {
  const int arch = QueryDeviceArch();
  if (arch < 80 || arch >= 90 || !KernelImageVersionAtLeast(QuantizeAffineSm86Int8Kernel<false, false>, 80) ||
      a.rows < 64U || a.outputs == 0U || a.w.k == 0U ||
      a.w.bits != 4U || (a.w.scale_type & kAffineF16Tiles) != 0U || a.w.group < 64U ||
      (a.w.group % 64U) != 0U || (a.w.k % kAffI8BK) != 0U || a.prepared == nullptr ||
      a.c != nullptr || a.relu2 || (a.x == nullptr && a.x_bf16 == nullptr) ||
      (a.y == nullptr && a.y_bf16 == nullptr) ||
      ((reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) != 0U) ||
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.row_bytes) & 15U) != 0U ||
      QueryBlockSharedBytes() < AffineInt8PipeSharedBytes<kAffI8BMSmall, 3>()) {
    return std::nullopt;
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint64_t q_bytes =
      ((static_cast<std::uint64_t>(a.rows) * a.w.k + 255U) / 256U) * 256U;
  const std::uint64_t d_bytes =
      ((static_cast<std::uint64_t>(a.rows) * (a.w.k >> 6U) * sizeof(float) + 255U) / 256U) * 256U;
  auto* const q_buf = static_cast<std::uint8_t*>(a.prepared);
  auto* const d_buf = reinterpret_cast<float*>(q_buf + q_bytes);
  auto* const sum_buf = reinterpret_cast<float*>(q_buf + q_bytes + d_bytes);

  const std::uint64_t total_blocks = static_cast<std::uint64_t>(a.rows) * (a.w.k >> 6U);
  const auto q_grid =
      static_cast<unsigned>(std::min<std::uint64_t>((total_blocks + 15U) / 16U, 65535U));
  const bool permuted = a.w.input_order != nullptr;
  if (a.x_bf16 != nullptr) {
    if (permuted) {
      QuantizeAffineSm86Int8Kernel<true, true><<<q_grid, 256, 0, s>>>(
          nullptr, static_cast<const __nv_bfloat16*>(a.x_bf16), a.x_stride, a.rows, a.w.k,
          a.w.input_order, reinterpret_cast<std::uint32_t*>(q_buf), d_buf, sum_buf);
    } else {
      QuantizeAffineSm86Int8Kernel<true, false><<<q_grid, 256, 0, s>>>(
          nullptr, static_cast<const __nv_bfloat16*>(a.x_bf16), a.x_stride, a.rows, a.w.k, nullptr,
          reinterpret_cast<std::uint32_t*>(q_buf), d_buf, sum_buf);
    }
  } else {
    if (permuted) {
      QuantizeAffineSm86Int8Kernel<false, true><<<q_grid, 256, 0, s>>>(
          a.x, nullptr, a.x_stride, a.rows, a.w.k, a.w.input_order,
          reinterpret_cast<std::uint32_t*>(q_buf), d_buf, sum_buf);
    } else {
      QuantizeAffineSm86Int8Kernel<false, false><<<q_grid, 256, 0, s>>>(
          a.x, nullptr, a.x_stride, a.rows, a.w.k, nullptr,
          reinterpret_cast<std::uint32_t*>(q_buf), d_buf, sum_buf);
    }
  }

  const bool zero_point = (a.w.scale_type & kAffineZeroPoint) != 0U;
  const std::uint32_t sms = static_cast<std::uint32_t>(std::max(QueryDeviceSms(), 1));
  const std::uint32_t tiles128 = Blocks(a.rows, static_cast<std::uint32_t>(kAffI8BM)) *
                                 Blocks(a.outputs, static_cast<std::uint32_t>(kAffI8BN));
  if (a.rows <= 256U || tiles128 < sms * 2U) {
    const bool ok =
        zero_point ? LaunchAffineInt8PipeInst<kAffI8BMSmall, 3, true>(a, q_buf, d_buf, sum_buf, s)
                   : LaunchAffineInt8PipeInst<kAffI8BMSmall, 3, false>(a, q_buf, d_buf, sum_buf, s);
    if (ok) return Launched("llmp.decode.affine_sm86_int8_pipe");
  }
  const bool ok =
      zero_point ? LaunchAffineInt8PipeInst<kAffI8BM, 3, true>(a, q_buf, d_buf, sum_buf, s)
                 : LaunchAffineInt8PipeInst<kAffI8BM, 3, false>(a, q_buf, d_buf, sum_buf, s);
  if (ok) return Launched("llmp.decode.affine_sm86_int8_pipe");
  return std::nullopt;
}

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 AffineSm86LoadStream128(const void* p) {
#if __CUDA_ARCH__ < 900
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
#else
  return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ std::uint32_t AffineSm86PackBf16x2(float lo, float hi) {
  const __nv_bfloat162 b = __float22bfloat162_rn(make_float2(lo, hi));
  std::uint32_t out;
  std::memcpy(&out, &b, 4);
  return out;
}

__device__ __forceinline__ void AffineSm86MmaBf16F32(float (&d)[4], const std::uint32_t (&a)[4],
                                                     std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float AffineSm86RowScale(const Operand& p, std::uint32_t row) {
  return p.tensor_scale != nullptr ? __ldg(p.tensor_scale + (row / p.rows_per_scale)) : 1.0f;
}

__device__ __forceinline__ float AffineSm86Glu(std::uint8_t kind, float g, float u, float limit) {
  const auto silu = [](float x) { return x / (1.0f + expf(-x)); };
  switch (kind) {
    case 1:
      return 0.5f * g * (1.0f + erff(g * 0.70710678118654752f)) * u;
    case 2:
      return 0.5f * g * (1.0f + tanhf(0.79788456080286536f * (g + (0.044715f * g * g * g)))) * u;
    case 3: {
      const float gc = fminf(g, limit);
      const float uc = fminf(fmaxf(u, -limit), limit);
      return silu(gc) * uc;
    }
    default:
      return silu(g) * u;
  }
}

// Unpack nibble pair (2*q, 2*q+1) from an 8-nibble uint32_t word into BF16x2 [0..15].
__device__ __forceinline__ std::uint32_t UnpackU4PairBf16(std::uint32_t u, std::uint32_t q) {
  const __nv_bfloat162 m = __float2bfloat162_rn(128.0f);
  std::uint32_t magic;
  std::memcpy(&magic, &m, 4);
  const std::uint32_t b = (u >> (q * 8U)) & 0xFFU;
  const std::uint32_t bits = (b & 0x0FU) | (((b >> 4U) & 0x0FU) << 16U) | magic;
  __nv_bfloat162 h;
  std::memcpy(&h, &bits, 4);
  const __nv_bfloat162 r = __hsub2(h, m);
  std::uint32_t out;
  std::memcpy(&out, &r, 4);
  return out;
}
#endif

// Register-direct mma.sync.aligned.m16n8k16 BF16 Tensor-Core small-M (M=2..8)
// kernel for MLX BF16-offset 4-bit affine weights (g32 / g64, plain or GLU) on
// sm_80+. Reads weights ONCE across M=2..8 tokens with 100%-coalesced
// ld.global.cs.v4.u32 streaming and 3-op direct U4->BF16x2 unpack.
// Bit-exact D-092 row-invariant across M=2..8.
template <int Regions, int kWarpsN, int kWarpsK>
__global__ void __launch_bounds__(128, 4) AffineBf16OffsetSm86SmallMMmaKernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(kWarpsN * kWarpsK == 4);
  static_assert(Regions == 1 || Regions == 2);
  constexpr std::uint32_t kThreads = 128U;
  constexpr std::uint32_t kTileOut = static_cast<std::uint32_t>(kWarpsN) * 16U;
  constexpr std::uint32_t kKIter = static_cast<std::uint32_t>(kWarpsK) * 128U;
  constexpr std::uint32_t kXStride = (kKIter / 2U) + 2U;
  __shared__ std::uint32_t x_smem[2][8][kXStride];
  __shared__ float x_sum32[2][8][kKIter / 32U];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t wn = warp % static_cast<std::uint32_t>(kWarpsN);
  const std::uint32_t wk = warp / static_cast<std::uint32_t>(kWarpsN);
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t g = lane >> 2U;  // 0..7
  const std::uint32_t q = lane & 3U;   // 0..3

  const std::uint32_t n0 = (blockIdx.x * kTileOut) + (wn * 16U);
  const std::uint32_t max_o = a.outputs - 1U;
  const std::uint32_t grp_shift = (a.w.group == 64U) ? 1U : 0U;
  const std::uint32_t total_iters = a.w.k / kKIter;
  const bool cold = (static_cast<std::uint64_t>(a.outputs) * a.w.row_bytes *
                     static_cast<std::uint64_t>(Regions)) > kSm86ColdWeightBytes;

  const std::uint64_t w_off0 =
      (static_cast<std::uint64_t>(wk) * 64U) + (static_cast<std::uint64_t>(q) << 4U);
  constexpr std::uint64_t kWIterStride = static_cast<std::uint64_t>(kKIter) >> 1U;

  const std::uint8_t* w0_base[Regions];
  const std::uint8_t* w1_base[Regions];
  const std::uint16_t* s0_base[Regions];
  const std::uint16_t* s1_base[Regions];
  const std::uint16_t* b0_base[Regions];
  const std::uint16_t* b1_base[Regions];
#pragma unroll
  for (int reg = 0; reg < Regions; ++reg) {
    const Operand& op = (reg == 0) ? a.w : a.w2;
    const std::uint32_t first = (reg == 0) ? a.first : a.first2;
    const std::uint32_t r0 = first + min(n0 + g, max_o);
    const std::uint32_t r1 = first + min(n0 + g + 8U, max_o);
    w0_base[reg] = op.data + (static_cast<std::uint64_t>(r0) * op.row_bytes) + w_off0;
    w1_base[reg] = op.data + (static_cast<std::uint64_t>(r1) * op.row_bytes) + w_off0;
    s0_base[reg] =
        reinterpret_cast<const std::uint16_t*>(op.scales + (static_cast<std::uint64_t>(r0) * op.scale_row_bytes));
    s1_base[reg] =
        reinterpret_cast<const std::uint16_t*>(op.scales + (static_cast<std::uint64_t>(r1) * op.scale_row_bytes));
    b0_base[reg] =
        reinterpret_cast<const std::uint16_t*>(op.biases + (static_cast<std::uint64_t>(r0) * op.scale_row_bytes));
    b1_base[reg] =
        reinterpret_cast<const std::uint16_t*>(op.biases + (static_cast<std::uint64_t>(r1) * op.scale_row_bytes));
  }

  const auto load_x = [&](int stage, std::uint32_t k0) {
    constexpr std::uint32_t kGroups8 = kKIter / 8U;
    const std::uint32_t total = a.rows * kGroups8;
    const std::uint32_t total_aligned = (total + 31U) & ~31U;
    for (std::uint32_t idx = tid; idx < total_aligned; idx += kThreads) {
      float s8 = 0.0f;
      std::uint32_t m = 0U;
      std::uint32_t g8 = 0U;
      if (idx < total) {
        m = idx / kGroups8;
        g8 = idx - (m * kGroups8);
        const float* const xp =
            a.x + (static_cast<std::uint64_t>(m) * a.x_stride) + k0 + (g8 * 8U);
        const float4 va = __ldg(reinterpret_cast<const float4*>(xp));
        const float4 vb = __ldg(reinterpret_cast<const float4*>(xp + 4U));
        std::uint32_t* const dst = &x_smem[stage][m][g8 * 4U];
        dst[0] = AffineSm86PackBf16x2(va.x, va.y);
        dst[1] = AffineSm86PackBf16x2(va.z, va.w);
        dst[2] = AffineSm86PackBf16x2(vb.x, vb.y);
        dst[3] = AffineSm86PackBf16x2(vb.z, vb.w);
        s8 = ((va.x + va.y) + (va.z + va.w)) + ((vb.x + vb.y) + (vb.z + vb.w));
      }
      s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
      s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
      if (idx < total && (g8 & 3U) == 0U) {
        x_sum32[stage][m][g8 >> 2U] = s8;
      }
    }
  };

  const auto load_w = [&](std::uint32_t iter_idx, uint4 (&w0)[Regions], uint4 (&w1)[Regions],
                          std::uint32_t (&sb0)[Regions], std::uint32_t (&sb1)[Regions]) {
    const std::uint64_t w_off = static_cast<std::uint64_t>(iter_idx) * kWIterStride;
    const std::uint32_t c32 = (iter_idx * (kKIter >> 5U)) + (wk * 4U) + q;
    const std::uint32_t grp = c32 >> grp_shift;
#pragma unroll
    for (int reg = 0; reg < Regions; ++reg) {
      w0[reg] = cold ? AffineSm86LoadStream128(w0_base[reg] + w_off)
                     : __ldg(reinterpret_cast<const uint4*>(w0_base[reg] + w_off));
      w1[reg] = cold ? AffineSm86LoadStream128(w1_base[reg] + w_off)
                     : __ldg(reinterpret_cast<const uint4*>(w1_base[reg] + w_off));
      const std::uint32_t sc0 = __ldg(s0_base[reg] + grp);
      const std::uint32_t bi0 = __ldg(b0_base[reg] + grp);
      const std::uint32_t sc1 = __ldg(s1_base[reg] + grp);
      const std::uint32_t bi1 = __ldg(b1_base[reg] + grp);
      sb0[reg] = sc0 | (bi0 << 16U);
      sb1[reg] = sc1 | (bi1 << 16U);
    }
  };

  float acc[Regions][4];
#pragma unroll
  for (int reg = 0; reg < Regions; ++reg) {
    acc[reg][0] = 0.0f;
    acc[reg][1] = 0.0f;
    acc[reg][2] = 0.0f;
    acc[reg][3] = 0.0f;
  }

  uint4 w0_cur[Regions];
  uint4 w1_cur[Regions];
  std::uint32_t sb0_cur[Regions];
  std::uint32_t sb1_cur[Regions];

  if (total_iters > 0U) {
    load_w(0U, w0_cur, w1_cur, sb0_cur, sb1_cur);
    load_x(0, 0U);
    __syncthreads();
  }

  const std::uint32_t x_warp_base = wk * 64U;
  const std::uint32_t m0_lane = q * 2U;
  const std::uint32_t m1_lane = m0_lane + 1U;
  for (std::uint32_t iter = 0U; iter < total_iters; ++iter) {
    const int cur = static_cast<int>(iter & 1U);
    const int nxt = cur ^ 1;
    uint4 w0_nxt[Regions];
    uint4 w1_nxt[Regions];
    std::uint32_t sb0_nxt[Regions];
    std::uint32_t sb1_nxt[Regions];
    if (iter + 1U < total_iters) {
      load_w(iter + 1U, w0_nxt, w1_nxt, sb0_nxt, sb1_nxt);
      load_x(nxt, (iter + 1U) * kKIter);
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const std::uint32_t xoff = x_warp_base + (static_cast<std::uint32_t>(h) * 16U) + q;
      const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
      const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
      const std::uint32_t xb2 = (g < a.rows) ? x_smem[cur][g][xoff + 8U] : 0U;
      const std::uint32_t xb3 = (g < a.rows) ? x_smem[cur][g][xoff + 12U] : 0U;
      const std::uint32_t sum_idx = (wk * 4U) + static_cast<std::uint32_t>(h);
      const float sx0 = (m0_lane < a.rows) ? x_sum32[cur][m0_lane][sum_idx] : 0.0f;
      const float sx1 = (m1_lane < a.rows) ? x_sum32[cur][m1_lane][sum_idx] : 0.0f;
#pragma unroll
      for (int reg = 0; reg < Regions; ++reg) {
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur[reg].x, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur[reg].y, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur[reg].x, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur[reg].y, h, 4);
          const std::uint32_t af[4] = {
              UnpackU4PairBf16(u0, q), UnpackU4PairBf16(v0, q),
              UnpackU4PairBf16(u1, q), UnpackU4PairBf16(v1, q)};
          AffineSm86MmaBf16F32(part, af, xb0, xb1);
        }
        {
          const std::uint32_t u2 = __shfl_sync(0xFFFFFFFFU, w0_cur[reg].z, h, 4);
          const std::uint32_t u3 = __shfl_sync(0xFFFFFFFFU, w0_cur[reg].w, h, 4);
          const std::uint32_t v2 = __shfl_sync(0xFFFFFFFFU, w1_cur[reg].z, h, 4);
          const std::uint32_t v3 = __shfl_sync(0xFFFFFFFFU, w1_cur[reg].w, h, 4);
          const std::uint32_t af[4] = {
              UnpackU4PairBf16(u2, q), UnpackU4PairBf16(v2, q),
              UnpackU4PairBf16(u3, q), UnpackU4PairBf16(v3, q)};
          AffineSm86MmaBf16F32(part, af, xb2, xb3);
        }
        const std::uint32_t sb0 = __shfl_sync(0xFFFFFFFFU, sb0_cur[reg], h, 4);
        const std::uint32_t sb1 = __shfl_sync(0xFFFFFFFFU, sb1_cur[reg], h, 4);
        const float sc0 = __uint_as_float(sb0 << 16U);
        const float bi0 = __uint_as_float(sb0 & ~0xFFFFU);
        const float sc1 = __uint_as_float(sb1 << 16U);
        const float bi1 = __uint_as_float(sb1 & ~0xFFFFU);
        acc[reg][0] = fmaf(sc0, part[0], fmaf(bi0, sx0, acc[reg][0]));
        acc[reg][1] = fmaf(sc0, part[1], fmaf(bi0, sx1, acc[reg][1]));
        acc[reg][2] = fmaf(sc1, part[2], fmaf(bi1, sx0, acc[reg][2]));
        acc[reg][3] = fmaf(sc1, part[3], fmaf(bi1, sx1, acc[reg][3]));
      }
    }

    if (iter + 1U < total_iters) {
      __syncthreads();
#pragma unroll
      for (int reg = 0; reg < Regions; ++reg) {
        w0_cur[reg] = w0_nxt[reg];
        w1_cur[reg] = w1_nxt[reg];
        sb0_cur[reg] = sb0_nxt[reg];
        sb1_cur[reg] = sb1_nxt[reg];
      }
    }
  }

  if constexpr (kWarpsK > 1) {
    __syncthreads();
    auto* const red = reinterpret_cast<float*>(&x_smem[0][0][0]);
    const std::uint32_t slot = ((wk * static_cast<std::uint32_t>(kWarpsN)) + wn) *
                               static_cast<std::uint32_t>(Regions) * 32U * 4U;
#pragma unroll
    for (int reg = 0; reg < Regions; ++reg) {
      float* const dst = red + slot + (static_cast<std::uint32_t>(reg) * 128U) + (lane * 4U);
      dst[0] = acc[reg][0];
      dst[1] = acc[reg][1];
      dst[2] = acc[reg][2];
      dst[3] = acc[reg][3];
    }
    __syncthreads();
    if (wk != 0U) return;
#pragma unroll
    for (int k_id = 1; k_id < kWarpsK; ++k_id) {
      const std::uint32_t src_slot = ((static_cast<std::uint32_t>(k_id) *
                                       static_cast<std::uint32_t>(kWarpsN)) +
                                      wn) *
                                     static_cast<std::uint32_t>(Regions) * 32U * 4U;
#pragma unroll
      for (int reg = 0; reg < Regions; ++reg) {
        const float* const src =
            red + src_slot + (static_cast<std::uint32_t>(reg) * 128U) + (lane * 4U);
        acc[reg][0] += src[0];
        acc[reg][1] += src[1];
        acc[reg][2] += src[2];
        acc[reg][3] += src[3];
      }
    }
  }

  const auto write_out = [&](std::uint32_t col, std::uint32_t m, float v0, float v1_glu) {
    if (col >= a.outputs || m >= a.rows) return;
    if constexpr (Regions == 2) {
      const float g_val = __fmul_rn(v0, AffineSm86RowScale(a.w, a.first + col));
      const float u_val = __fmul_rn(v1_glu, AffineSm86RowScale(a.w2, a.first2 + col));
      a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + col] =
          AffineSm86Glu(a.glu, g_val, u_val, a.limit);
    } else {
      float out = __fmul_rn(v0, AffineSm86RowScale(a.w, a.first + col));
      if (a.c != nullptr) {
        out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(m) * a.c_stride) + col]);
      }
      if (a.relu2) {
        out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
      }
      a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + col] = out;
    }
  };

  const std::uint32_t col0 = n0 + g;
  const std::uint32_t col1 = n0 + g + 8U;
  if constexpr (Regions == 2) {
    write_out(col0, m0_lane, acc[0][0], acc[1][0]);
    write_out(col0, m1_lane, acc[0][1], acc[1][1]);
    write_out(col1, m0_lane, acc[0][2], acc[1][2]);
    write_out(col1, m1_lane, acc[0][3], acc[1][3]);
  } else {
    write_out(col0, m0_lane, acc[0][0], 0.0f);
    write_out(col0, m1_lane, acc[0][1], 0.0f);
    write_out(col1, m0_lane, acc[0][2], 0.0f);
    write_out(col1, m1_lane, acc[0][3], 0.0f);
  }
#else
  (void)a;
#endif
}

template <int kWarpsN, int kWarpsK>
__global__ void __launch_bounds__(128, 4)
    AffineBf16OffsetSm86SmallMMmaMultiKernel(const MultiArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(kWarpsN * kWarpsK == 4);
  constexpr std::uint32_t kThreads = 128U;
  constexpr std::uint32_t kTileOut = static_cast<std::uint32_t>(kWarpsN) * 16U;
  constexpr std::uint32_t kKIter = static_cast<std::uint32_t>(kWarpsK) * 128U;
  constexpr std::uint32_t kXStride = (kKIter / 2U) + 2U;
  __shared__ std::uint32_t x_smem[2][8][kXStride];
  __shared__ float x_sum32[2][8][kKIter / 32U];

  std::uint32_t tile_off[kMaxMultiProjs + 1];
  tile_off[0] = 0U;
#pragma unroll
  for (std::uint32_t i = 0U; i < kMaxMultiProjs; ++i) {
    tile_off[i + 1] =
        tile_off[i] + (i < a.num_projs ? ((a.outputs[i] + kTileOut - 1U) / kTileOut) : 0U);
  }
  const std::uint32_t tile_n = blockIdx.x;
  if (tile_n >= tile_off[a.num_projs]) return;
  std::uint32_t proj = 0U;
#pragma unroll
  for (std::uint32_t i = 1U; i < kMaxMultiProjs; ++i) {
    if (i < a.num_projs && tile_n >= tile_off[i]) proj = i;
  }
  const Operand p = a.w[proj];
  const std::uint32_t first = a.first[proj];
  const std::uint32_t outputs = a.outputs[proj];
  float* const y_base = a.y[proj];
  const std::uint32_t y_stride = a.y_stride[proj];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t wn = warp % static_cast<std::uint32_t>(kWarpsN);
  const std::uint32_t wk = warp / static_cast<std::uint32_t>(kWarpsN);
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (wn * 16U);
  const std::uint32_t max_o = outputs - 1U;
  const std::uint32_t grp_shift = (p.group == 64U) ? 1U : 0U;
  const std::uint32_t total_iters = p.k / kKIter;
  const bool cold = (static_cast<std::uint64_t>(outputs) * p.row_bytes) > kSm86ColdWeightBytes;

  const std::uint64_t w_off0 =
      (static_cast<std::uint64_t>(wk) * 64U) + (static_cast<std::uint64_t>(q) << 4U);
  constexpr std::uint64_t kWIterStride = static_cast<std::uint64_t>(kKIter) >> 1U;

  const std::uint32_t r0 = first + min(n0 + g, max_o);
  const std::uint32_t r1 = first + min(n0 + g + 8U, max_o);
  const std::uint8_t* const w0_base = p.data + (static_cast<std::uint64_t>(r0) * p.row_bytes) + w_off0;
  const std::uint8_t* const w1_base = p.data + (static_cast<std::uint64_t>(r1) * p.row_bytes) + w_off0;
  const std::uint16_t* const s0_base =
      reinterpret_cast<const std::uint16_t*>(p.scales + (static_cast<std::uint64_t>(r0) * p.scale_row_bytes));
  const std::uint16_t* const s1_base =
      reinterpret_cast<const std::uint16_t*>(p.scales + (static_cast<std::uint64_t>(r1) * p.scale_row_bytes));
  const std::uint16_t* const b0_base =
      reinterpret_cast<const std::uint16_t*>(p.biases + (static_cast<std::uint64_t>(r0) * p.scale_row_bytes));
  const std::uint16_t* const b1_base =
      reinterpret_cast<const std::uint16_t*>(p.biases + (static_cast<std::uint64_t>(r1) * p.scale_row_bytes));

  const auto load_x = [&](int stage, std::uint32_t k0) {
    constexpr std::uint32_t kGroups8 = kKIter / 8U;
    const std::uint32_t total = a.rows * kGroups8;
    const std::uint32_t total_aligned = (total + 31U) & ~31U;
    for (std::uint32_t idx = tid; idx < total_aligned; idx += kThreads) {
      float s8 = 0.0f;
      std::uint32_t m = 0U;
      std::uint32_t g8 = 0U;
      if (idx < total) {
        m = idx / kGroups8;
        g8 = idx - (m * kGroups8);
        const float* const xp =
            a.x + (static_cast<std::uint64_t>(m) * a.x_stride) + k0 + (g8 * 8U);
        const float4 va = __ldg(reinterpret_cast<const float4*>(xp));
        const float4 vb = __ldg(reinterpret_cast<const float4*>(xp + 4U));
        std::uint32_t* const dst = &x_smem[stage][m][g8 * 4U];
        dst[0] = AffineSm86PackBf16x2(va.x, va.y);
        dst[1] = AffineSm86PackBf16x2(va.z, va.w);
        dst[2] = AffineSm86PackBf16x2(vb.x, vb.y);
        dst[3] = AffineSm86PackBf16x2(vb.z, vb.w);
        s8 = ((va.x + va.y) + (va.z + va.w)) + ((vb.x + vb.y) + (vb.z + vb.w));
      }
      s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
      s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
      if (idx < total && (g8 & 3U) == 0U) {
        x_sum32[stage][m][g8 >> 2U] = s8;
      }
    }
  };

  const auto load_w = [&](std::uint32_t iter_idx, uint4& w0, uint4& w1, std::uint32_t& sb0,
                          std::uint32_t& sb1) {
    const std::uint64_t w_off = static_cast<std::uint64_t>(iter_idx) * kWIterStride;
    const std::uint32_t c32 = (iter_idx * (kKIter >> 5U)) + (wk * 4U) + q;
    const std::uint32_t grp = c32 >> grp_shift;
    w0 = cold ? AffineSm86LoadStream128(w0_base + w_off)
              : __ldg(reinterpret_cast<const uint4*>(w0_base + w_off));
    w1 = cold ? AffineSm86LoadStream128(w1_base + w_off)
              : __ldg(reinterpret_cast<const uint4*>(w1_base + w_off));
    sb0 = static_cast<std::uint32_t>(__ldg(s0_base + grp)) |
          (static_cast<std::uint32_t>(__ldg(b0_base + grp)) << 16U);
    sb1 = static_cast<std::uint32_t>(__ldg(s1_base + grp)) |
          (static_cast<std::uint32_t>(__ldg(b1_base + grp)) << 16U);
  };

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint4 w0_cur, w1_cur;
  std::uint32_t sb0_cur = 0U, sb1_cur = 0U;
  if (total_iters > 0U) {
    load_w(0U, w0_cur, w1_cur, sb0_cur, sb1_cur);
    load_x(0, 0U);
    __syncthreads();
  }

  const std::uint32_t x_warp_base = wk * 64U;
  const std::uint32_t m0_lane = q * 2U;
  const std::uint32_t m1_lane = m0_lane + 1U;
  for (std::uint32_t iter = 0U; iter < total_iters; ++iter) {
    const int cur = static_cast<int>(iter & 1U);
    const int nxt = cur ^ 1;
    uint4 w0_nxt, w1_nxt;
    std::uint32_t sb0_nxt = 0U, sb1_nxt = 0U;
    if (iter + 1U < total_iters) {
      load_w(iter + 1U, w0_nxt, w1_nxt, sb0_nxt, sb1_nxt);
      load_x(nxt, (iter + 1U) * kKIter);
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const std::uint32_t xoff = x_warp_base + (static_cast<std::uint32_t>(h) * 16U) + q;
      const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
      const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
      const std::uint32_t xb2 = (g < a.rows) ? x_smem[cur][g][xoff + 8U] : 0U;
      const std::uint32_t xb3 = (g < a.rows) ? x_smem[cur][g][xoff + 12U] : 0U;
      const std::uint32_t sum_idx = (wk * 4U) + static_cast<std::uint32_t>(h);
      const float sx0 = (m0_lane < a.rows) ? x_sum32[cur][m0_lane][sum_idx] : 0.0f;
      const float sx1 = (m1_lane < a.rows) ? x_sum32[cur][m1_lane][sum_idx] : 0.0f;
      float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      {
        const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur.x, h, 4);
        const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur.y, h, 4);
        const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur.x, h, 4);
        const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur.y, h, 4);
        const std::uint32_t af[4] = {
            UnpackU4PairBf16(u0, q), UnpackU4PairBf16(v0, q),
            UnpackU4PairBf16(u1, q), UnpackU4PairBf16(v1, q)};
        AffineSm86MmaBf16F32(part, af, xb0, xb1);
      }
      {
        const std::uint32_t u2 = __shfl_sync(0xFFFFFFFFU, w0_cur.z, h, 4);
        const std::uint32_t u3 = __shfl_sync(0xFFFFFFFFU, w0_cur.w, h, 4);
        const std::uint32_t v2 = __shfl_sync(0xFFFFFFFFU, w1_cur.z, h, 4);
        const std::uint32_t v3 = __shfl_sync(0xFFFFFFFFU, w1_cur.w, h, 4);
        const std::uint32_t af[4] = {
            UnpackU4PairBf16(u2, q), UnpackU4PairBf16(v2, q),
            UnpackU4PairBf16(u3, q), UnpackU4PairBf16(v3, q)};
        AffineSm86MmaBf16F32(part, af, xb2, xb3);
      }
      const std::uint32_t sb0 = __shfl_sync(0xFFFFFFFFU, sb0_cur, h, 4);
      const std::uint32_t sb1 = __shfl_sync(0xFFFFFFFFU, sb1_cur, h, 4);
      const float sc0 = __uint_as_float(sb0 << 16U);
      const float bi0 = __uint_as_float(sb0 & ~0xFFFFU);
      const float sc1 = __uint_as_float(sb1 << 16U);
      const float bi1 = __uint_as_float(sb1 & ~0xFFFFU);
      acc[0] = fmaf(sc0, part[0], fmaf(bi0, sx0, acc[0]));
      acc[1] = fmaf(sc0, part[1], fmaf(bi0, sx1, acc[1]));
      acc[2] = fmaf(sc1, part[2], fmaf(bi1, sx0, acc[2]));
      acc[3] = fmaf(sc1, part[3], fmaf(bi1, sx1, acc[3]));
    }
    if (iter + 1U < total_iters) {
      __syncthreads();
      w0_cur = w0_nxt;
      w1_cur = w1_nxt;
      sb0_cur = sb0_nxt;
      sb1_cur = sb1_nxt;
    }
  }

  if constexpr (kWarpsK > 1) {
    __syncthreads();
    auto* const red = reinterpret_cast<float*>(&x_smem[0][0][0]);
    const std::uint32_t slot = ((wk * static_cast<std::uint32_t>(kWarpsN)) + wn) * 128U;
    float* const dst = red + slot + (lane * 4U);
    dst[0] = acc[0];
    dst[1] = acc[1];
    dst[2] = acc[2];
    dst[3] = acc[3];
    __syncthreads();
    if (wk != 0U) return;
#pragma unroll
    for (int k_id = 1; k_id < kWarpsK; ++k_id) {
      const std::uint32_t src_slot =
          ((static_cast<std::uint32_t>(k_id) * static_cast<std::uint32_t>(kWarpsN)) + wn) * 128U;
      const float* const src = red + src_slot + (lane * 4U);
      acc[0] += src[0];
      acc[1] += src[1];
      acc[2] += src[2];
      acc[3] += src[3];
    }
  }

  const auto write_out = [&](std::uint32_t col, std::uint32_t m, float v) {
    if (col >= outputs || m >= a.rows) return;
    y_base[(static_cast<std::uint64_t>(m) * y_stride) + col] =
        __fmul_rn(v, AffineSm86RowScale(p, first + col));
  };
  const std::uint32_t col0 = n0 + g;
  const std::uint32_t col1 = n0 + g + 8U;
  write_out(col0, m0_lane, acc[0]);
  write_out(col0, m1_lane, acc[1]);
  write_out(col1, m0_lane, acc[2]);
  write_out(col1, m1_lane, acc[3]);
#else
  (void)a;
#endif
}

template <int Regions>
void LaunchAffineBf16OffsetSm86SmallMMmaChunk(const Args& a, int sms, cudaStream_t s) {
  const auto launch_cfg = [&]<int kWarpsN, int kWarpsK>() {
    const dim3 grid(Blocks(a.outputs, static_cast<std::uint32_t>(kWarpsN * 16)));
    AffineBf16OffsetSm86SmallMMmaKernel<Regions, kWarpsN, kWarpsK><<<grid, 128, 0, s>>>(a);
  };
  const std::uint32_t target_ctas = static_cast<std::uint32_t>(sms * 2);
  if ((a.w.k % 512U) == 0U && Blocks(a.outputs, 32U) < target_ctas) {
    launch_cfg.template operator()<1, 4>();
    return;
  }
  if ((a.w.k % 256U) == 0U && Blocks(a.outputs, 64U) < target_ctas) {
    launch_cfg.template operator()<2, 2>();
    return;
  }
  launch_cfg.template operator()<4, 1>();
}

}  // namespace

bool TryLaunchAffineBf16OffsetSm86SmallMMma(const Args& a, bool glu, Stream stream) {
  const int cc = QueryDeviceArch();
  if (cc < 80 || cc >= 90) return false;
  if (a.rows < 2U || a.rows > 8U || a.outputs == 0U || (a.w.k % 128U) != 0U ||
      !a.bf16_input_truncation || a.x == nullptr ||
      (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U ||
      a.order != nullptr || (glu && (a.glu > 3U || a.up_limit != 0.0f))) {
    return false;
  }
  const int sms = std::max(QueryDeviceSms(), 1);
  auto* const s = static_cast<cudaStream_t>(stream);
  if (glu) {
    LaunchAffineBf16OffsetSm86SmallMMmaChunk<2>(a, sms, s);
  } else {
    LaunchAffineBf16OffsetSm86SmallMMmaChunk<1>(a, sms, s);
  }
  return true;
}

bool TryLaunchAffineBf16OffsetSm86SmallMMmaMulti(const MultiArgs& a, Stream stream) {
  const int cc = QueryDeviceArch();
  if (cc < 80 || cc >= 90) return false;
  if (a.rows < 2U || a.rows > 8U || a.num_projs == 0U || (a.w[0].k % 128U) != 0U ||
      !a.bf16_input_truncation || a.x == nullptr ||
      (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U) {
    return false;
  }
  const int sms = std::max(QueryDeviceSms(), 1);
  const std::uint32_t target_ctas = static_cast<std::uint32_t>(sms * 2);
  auto* const s = static_cast<cudaStream_t>(stream);
  const auto launch_cfg = [&]<int kWarpsN, int kWarpsK>() {
    constexpr std::uint32_t kTileOut = static_cast<std::uint32_t>(kWarpsN * 16);
    std::uint32_t total_tiles = 0U;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
    }
    AffineBf16OffsetSm86SmallMMmaMultiKernel<kWarpsN, kWarpsK><<<dim3(total_tiles), 128, 0, s>>>(a);
  };
  std::uint32_t tiles64 = 0U;
  std::uint32_t tiles32 = 0U;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    tiles64 += (a.outputs[i] + 63U) / 64U;
    tiles32 += (a.outputs[i] + 31U) / 32U;
  }
  if ((a.w[0].k % 512U) == 0U && tiles32 < target_ctas) {
    launch_cfg.template operator()<1, 4>();
  } else if ((a.w[0].k % 256U) == 0U && tiles64 < target_ctas) {
    launch_cfg.template operator()<2, 2>();
  } else {
    launch_cfg.template operator()<4, 1>();
  }
  return true;
}

}  // namespace llmp::kernels::decode
