// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Every template over the affine integer quantization decoder; the act-order
// decoder's row gather, and the input gathers its products run first (D-133).

#include <cooperative_groups.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>

#include "kernels/decode/affine_tiles.h"
#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/sm86_kernels.h"
#include "kernels/decode/templates.cuh"
#include "kernels/device/device_features.cuh"

namespace llmp::kernels::decode {
// Forward declaration for 128x128 pipelined BF16 affine dense prefill.
bool AffineDensePipeBf16Fits(const Operand& w);
namespace {

namespace cg = cooperative_groups;

// The tile templates' element follows the operand: F16 for a model that
// computes in F16 (kAffineF16Tiles), BF16 otherwise; the decoded values are
// the same.
template <bool kMma>
Status LaunchAffineMatrix(const Args& a, Stream stream) {
  if constexpr (kMma) {
    if ((a.w.scale_type & kAffineF16Tiles) != 0)
      return LaunchMatrix<AffineSplitF16, true>(a, stream);
    if (FracQ4G256W4A8Fits(a.w) && a.x != nullptr && a.y != nullptr && a.x_bf16 == nullptr &&
        a.y_bf16 == nullptr && AffineDeviceHas(execution::kDp4a)) {
      return LaunchFracQ4G256W4A8(a, stream);
    }
    if (a.rows >= 128U && a.outputs >= 1U && a.w.k >= 128U && AffineDensePipeBf16Fits(a.w) &&
        a.x != nullptr && ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) == 0U) &&
        // BF16 mma.sync, staged with cp.async (both arrive with kBf16Mma).
        ((a.x_stride & 3U) == 0U) && AffineDeviceHas(execution::kBf16Mma)) {
      return LaunchAffineDensePipe(a, stream);
    }
  }
  return LaunchMatrix<AffineSplit, kMma>(a, stream);
}
// ------------------------------------------------ the affine vector products
//
// F11-2b: 4-bit affine weights (groups of 32, 64 or a multiple of 128) at
// decode rows on tensor cores. A warp computes 16 output rows over its
// share of K. It stages its rows' codes in shared memory with cp.async,
// 256 contiguous bytes (four chunks of 128 values) a row a stage, 16 lanes a
// row as the F32 vector kernel streams a row; each lane (g = lane / 4,
// q = lane % 4) then reads, for rows g + 8 r, each group's words at q. The
// K order inside an mma step is free (A and B fill the same slots), so a
// lane's values feed its own slots in that order and every step stays in
// one group.
//
//   A: the codes minus the zero point (AWQ, GPTQ, compressed-tensors), or
//      minus 8 (MLX, whose bias then becomes b + 8 s), exact in F16 (the
//      tiles' element for every model since F11-2d);
//   B: column c holds part c % kParts of input row c / kParts, the F32
//      input split into a sum of two rounded F16 parts, within 2^-22 of
//      it. Each input row is first scaled by a power of two that puts its largest
//      |x| in [2^14, 2^15) (exact: F16's range then holds every value, and
//      the row's output is scaled back, again exactly, before its row
//      scale), so no input overflows F16 or loses its precision below it;
//   per chunk and group, in F32: y += s (A B) [+ (b + 8 s) times the
//      group's input sum, in a row's part-0 column]; warps that share a
//      tile (split-K, chosen by N, K and the device only) are then summed
//      in warp order, and a row's parts in order.
//
// A row's arithmetic never depends on the other rows: each column's sums
// are its own whatever the n-tiles, so the product is row-invariant. Other
// widths and groups, and devices without mma.sync, keep VectorKernel.
//
// Shape rule (AffineTilesPay, affine_tiles.h): the tensor-core form runs
// only when the product's codes (N K / 2 bytes, twice for a GLU) reach the
// device's measured bytes an SM for the tiles' form and kind; smaller
// products, and devices, forms or kinds without a measured win, run
// VectorKernel. VectorPath::kAuto (the row-invariant declarations, which
// D-092 verify plans take) reads N, K, the format and the device, never the
// rows, so a weight's kernel is the same at every batch; kAutoRows (the
// `.rows` declarations) also reads the rows, the tiles running only at the
// row counts where they measured faster. kTiles and kF32 force one form
// (tests, benchmark).
inline constexpr int kAffineWarps = 4;

// Single-part direct F16 input tag for ordinary decode (.rows) on F16-activation
// affine weights (AWQ/GPTQ): avoids prescale scan (AffineRowMost) and halves
// prepared input SMEM / cp.async traffic while keeping F16 tensor-core MMA.
struct Half1 {};

template <class T>
struct Element2;
template <>
struct Element2<__half> {
  using Type = __half2;
  static constexpr std::uint32_t kMagic = 0x64006400U;  // 1024 in each half
  static constexpr int kParts = 2;
};
template <>
struct Element2<Half1> {
  using Type = __half2;
  static constexpr std::uint32_t kMagic = 0x64006400U;  // 1024 in each half
  static constexpr int kParts = 1;
};
template <>
struct Element2<__nv_bfloat16> {
  using Type = __nv_bfloat162;
  static constexpr std::uint32_t kMagic = 0x43004300U;  // 128 in each bf16
  static constexpr float kMagicValue = 128.0f;
  static constexpr int kParts = 1;
};

template <class T>
__device__ __forceinline__ void AffineMma(float (&c)[4], const std::uint32_t (&a)[4],
                                          std::uint32_t b0, std::uint32_t b1) {
  if constexpr (std::is_same_v<T, Half1>) {
    Mma<__half>(c, a, b0, b1);
  } else {
    Mma<T>(c, a, b0, b1);
  }
}

template <class T>
__device__ __forceinline__ std::uint32_t PackPair(T lo, T hi) {
  if constexpr (std::is_same_v<T, __half>) {
    return static_cast<std::uint32_t>(__half_as_ushort(lo)) |
           (static_cast<std::uint32_t>(__half_as_ushort(hi)) << 16U);
  } else {
    static_assert(std::is_same_v<T, __nv_bfloat16>, "the vector tiles are F16 or BF16");
    return static_cast<std::uint32_t>(__bfloat16_as_ushort(lo)) |
           (static_cast<std::uint32_t>(__bfloat16_as_ushort(hi)) << 16U);
  }
}

// Codes j and j + 4 of an 8-code word minus the centre, exact:
// (magic + code) - (magic + centre) in the element's pairs.
template <class T>
__device__ __forceinline__ std::uint32_t CodePair(std::uint32_t word, int j, std::uint32_t centre) {
  using T2 = typename Element2<T>::Type;
  const std::uint32_t m = ((word >> (4 * j)) & 0x000F000FU) | Element2<T>::kMagic;
  T2 a;
  T2 b;
  memcpy(&a, &m, 4);
  memcpy(&b, &centre, 4);
  const T2 r = __hsub2(a, b);
  std::uint32_t out = 0;
  memcpy(&out, &r, 4);
  return out;
}

// Exact F16 scaled decode for symmetric 4-bit codes (q - 8 in [-8, 7]) with
// normal BF16 scales (8-bit significand): |q - 8| * M <= 7 * 255 = 1785 < 2^11,
// so (q - 8) * bf16_scale is bit-exact in F16 with zero rounding error.
__device__ __forceinline__ std::uint32_t CodePairScaledF16(std::uint32_t word, int j,
                                                           std::uint32_t centre, __half2 scale2) {
  const std::uint32_t m = ((word >> (4 * j)) & 0x000F000FU) | Element2<__half>::kMagic;
  __half2 a;
  __half2 b;
  memcpy(&a, &m, 4);
  memcpy(&b, &centre, 4);
  const __half2 r = __hmul2(__hsub2(a, b), scale2);
  std::uint32_t out = 0;
  memcpy(&out, &r, 4);
  return out;
}

__device__ __forceinline__ bool Bf16ScaleExactInF16(std::uint32_t sc_bits) {
  const std::uint32_t mag = sc_bits & 0x7FFFU;
  return mag == 0U || (mag >= 0x3880U && mag <= 0x4580U);
}

// A row's group: its F32 scale, the offset that multiplies the input's sum
// (b + 8 s with biases, 0 otherwise) and the centre pair subtracted from
// the codes (magic + zero point, magic + 8 with biases, magic otherwise).
struct AffineGroupValues {
  float s = 0.0f;
  float o = 0.0f;
  std::uint32_t centre = 0;
};

// A row's group as loaded (the loads issued a chunk ahead, the values
// decoded when the chunk is summed): the scale's bits and the zero point's
// byte or the bias's bits.
struct AffineGroupBits {
  std::uint32_t scale = 0;
  std::uint32_t extra = 0;
};

__device__ __forceinline__ std::uint32_t AffineScalarBits(const std::uint8_t* at,
                                                          std::uint8_t elem) {
  if (elem == 3U) return __ldg(reinterpret_cast<const std::uint32_t*>(at));
  return __ldg(reinterpret_cast<const unsigned short*>(at));
}
__device__ __forceinline__ float AffineScalar(std::uint32_t bits, std::uint8_t elem) {
  if (elem == 3U) return __uint_as_float(bits);
  return elem == 2U ? __uint_as_float(bits << 16U)
                    : __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ AffineGroupBits AffineGroupLoad(const Operand& p, std::uint32_t row,
                                                           std::uint32_t g) {
  const std::uint8_t elem = p.scale_type & kAffineScaleElement;
  const std::uint64_t at =
      (row * static_cast<std::uint64_t>(p.scale_row_bytes)) + (g * (elem == 3U ? 4U : 2U));
  AffineGroupBits b;
  b.scale = AffineScalarBits(p.scales + at, elem);
  if ((p.scale_type & kAffineZeroPoint) != 0) {
    if (p.biases != nullptr) {
      const std::uint64_t zero_row = (((p.k / p.group) * 4U) + 7U) / 8U;
      b.extra = __ldg(p.biases + (row * zero_row) + (g / 2U));
    }
  } else if (p.biases != nullptr) {
    b.extra = AffineScalarBits(p.biases + at, elem);
  }
  return b;
}

template <class T>
__device__ __forceinline__ AffineGroupValues AffineGroupOf(const Operand& p, AffineGroupBits b,
                                                           std::uint32_t g) {
  static_assert(
      std::is_same_v<T, __half> || std::is_same_v<T, Half1> || std::is_same_v<T, __nv_bfloat16>,
      "the vector tiles are F16 or BF16");
  const std::uint8_t elem = p.scale_type & kAffineScaleElement;
  AffineGroupValues v;
  v.s = AffineScalar(b.scale, elem);
  std::uint32_t centre_int = 0U;
  if ((p.scale_type & kAffineZeroPoint) != 0) {
    centre_int = (p.biases == nullptr) ? (1U << (p.bits - 1U))
                                       : ((g & 1U) != 0 ? (b.extra >> 4U) & 15U : b.extra & 15U);
  } else if (p.biases != nullptr) {
    centre_int = 8U;
    const float raw_b = AffineScalar(b.extra, elem);
    v.o = ((p.scale_type & kAffineFractionalOffset) != 0U) ? ((raw_b + 8.0f) * v.s)
                                                           : fmaf(8.0f, v.s, raw_b);
  }
  // Exact in F16: 1024.0f is 0x6400 (ULP = 1.0f), so 1024 + c for c in [0, 15]
  // is 0x6400 | c in each lane.
  v.centre = Element2<T>::kMagic | centre_int | (centre_int << 16U);
  return v;
}

// Shared-memory staging (cp.async, 16 bytes a lane; 16 lanes copy a row's
// 256-byte run, as the F32 vector kernel streams a row) and the reads of a
// lane's code words from it.
[[maybe_unused]] inline constexpr std::uint64_t kAffineStreamWeightsBytes = std::uint64_t{4} << 20U;

[[maybe_unused]] __device__ __forceinline__ std::uint64_t MakeL2EvictFirstPolicy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  std::uint64_t policy = 0ULL;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
  return policy;
#else
  return 0ULL;
#endif
}

__device__ __forceinline__ void CpAsync16(void* to, const void* from) {
  const auto at = static_cast<std::uint32_t>(__cvta_generic_to_shared(to));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(at), "l"(from) : "memory");
}
[[maybe_unused]] __device__ __forceinline__ void CpAsync16EvictFirst(void* to, const void* from,
                                                                     std::uint64_t l2_policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const auto at = static_cast<std::uint32_t>(__cvta_generic_to_shared(to));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
               :
               : "r"(at), "l"(from), "l"(l2_policy)
               : "memory");
#else
  (void)l2_policy;
  CpAsync16(to, from);
#endif
}
[[maybe_unused]] __device__ __forceinline__ uint4 LoadGlobalEvictFirstU4(const void* ptr,
                                                                         std::uint64_t l2_policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint4 v;
  asm volatile("ld.global.cs.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr), "l"(l2_policy));
  return v;
#else
  (void)l2_policy;
  return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}
__device__ __forceinline__ void CpAsync16Ca(void* to, const void* from) {
  const auto at = static_cast<std::uint32_t>(__cvta_generic_to_shared(to));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(at), "l"(from) : "memory");
}
__device__ __forceinline__ void CpAsync4(void* to, const void* from) {
  const auto at = static_cast<std::uint32_t>(__cvta_generic_to_shared(to));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" : : "r"(at), "l"(from) : "memory");
}
__device__ __forceinline__ void CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" : : : "memory");
}
template <int kPending>
__device__ __forceinline__ void CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kPending) : "memory");
}
template <int kWords>
__device__ __forceinline__ void LoadSharedWords(const std::uint8_t* at, std::uint32_t* w) {
  if constexpr (kWords == 4) {
    const uint4 v = *reinterpret_cast<const uint4*>(at);
    w[0] = v.x;
    w[1] = v.y;
    w[2] = v.z;
    w[3] = v.w;
  } else if constexpr (kWords == 2) {
    const uint2 v = *reinterpret_cast<const uint2*>(at);
    w[0] = v.x;
    w[1] = v.y;
  } else {
    w[0] = *reinterpret_cast<const std::uint32_t*>(at);
  }
}

// A stage is kAffineStageChunks chunks of each of a warp's rows, 256 bytes
// a row; the 16-byte units of row r are swizzled (byte offsets XOR
// AffineSwizzle) so that the rows one shared read touches fall in
// different banks.
inline constexpr std::uint32_t kAffineChunk = 128;
inline constexpr std::uint32_t kAffineChunkBytes = kAffineChunk / 2;
inline constexpr std::uint32_t kAffineStageChunks = 4;
inline constexpr std::uint32_t kAffinePitch = kAffineStageChunks * kAffineChunkBytes;
// One 16-row m-tile a warp (two measured never faster and were never chosen
// on a GB10 or sm_86: their residency halves, F11-2b) and two stages in
// flight (the codes of one ahead; three or four measured no faster).
inline constexpr int kAffineStages = 2;
inline constexpr int kAffineInputOwn = 0;
inline constexpr int kAffineInputRing = 1;
inline constexpr int kAffineInputGlobal = 2;
template <int kMt>
inline constexpr std::uint32_t kAffineSharedBytes =
    kAffineWarps * kAffineStages * 16U * kMt * kAffinePitch;
// The fewest n-tiles an instance of kMt m-tiles runs: XM8b's two m-tiles a
// warp run only past one n-tile (five or more rows), so their occupancy and
// shared memory are read from their 2-n-tile instance.
constexpr int AffineSmallestNt(int mt) { return mt == 1 ? 1 : 2; }
// A read takes 64 / kP bytes of each of 128 kP / 64 rows a bank cycle: row
// r's run XOR (r mod (128 kP / 64)) times 64 / kP.
template <int kP>
__device__ __forceinline__ std::uint32_t AffineSwizzle(std::uint32_t r) {
  constexpr std::uint32_t kSpan = 64U / kP;
  return (r & ((128U / kSpan) - 1U)) * kSpan;
}

// 1 / s for a normal power of two s (2^-126 to 2^127), exact.
__device__ __forceinline__ float InversePow2(float s) {
  return __int_as_float((254 << 23) - __float_as_int(s));
}

// One part of eight input values (one code word's), packed in the word's
// fragment order: pair u holds values u and u + 4. Part e is the residual
// after parts 0 to e - 1, rounded to F16; the two parts sum to the
// (prescaled) input within 2^-22.
template <class T>
__device__ __forceinline__ void InputPart(const float (&v)[8], std::uint32_t e,
                                          std::uint32_t (&out)[4]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    (void)e;
#pragma unroll
    for (int u = 0; u < 4; ++u) out[u] = decode::PackPair<__nv_bfloat16>(v[u], v[u + 4]);
    return;
  } else if constexpr (std::is_same_v<T, Half1>) {
    (void)e;
#pragma unroll
    for (int u = 0; u < 4; ++u)
      out[u] = PackPair<__half>(__float2half_rn(v[u]), __float2half_rn(v[u + 4]));
    return;
  } else {
    constexpr int kParts = Element2<T>::kParts;
    float r[8];
#pragma unroll
    for (int l = 0; l < 8; ++l) r[l] = v[l];
#pragma unroll
    for (int s = 0; s + 1 < kParts; ++s) {
      if (static_cast<std::uint32_t>(s) < e) {
#pragma unroll
        for (int l = 0; l < 8; ++l) r[l] -= __half2float(__float2half_rn(r[l]));
      }
    }
    __half h[8];
#pragma unroll
    for (int l = 0; l < 8; ++l) h[l] = __float2half_rn(r[l]);
#pragma unroll
    for (int u = 0; u < 4; ++u) out[u] = PackPair(h[u], h[u + 4]);
  }
}

// F16: an input row's power-of-two scale 2^(15 - e) from the bits m of its
// largest |x| over all of K (an unsigned maximum of the magnitudes' bits),
// m in [2^(e - 1), 2^e), so the scaled largest is in [2^14, 2^15); 1 for a
// row of zeros or one holding an infinity or NaN.
__device__ __forceinline__ float AffineScaleOfMost(std::uint32_t m) {
  float scale = 1.0f;
  if (m != 0U && m < 0x7F800000U) {
    int e = 0;
    (void)frexpf(__uint_as_float(m), &e);  // m in [2^(e - 1), 2^e)
    const int k = max(-126, min(126, 15 - e));
    scale = __int_as_float((127 + k) << 23);
  }
  return scale;
}

// The largest |x| bits of one input row's k values (k / 4 a multiple of
// nothing in particular), over every thread of the block: each thread a
// stretch, a warp's maximum, then the block's in `most` (zeroed before).
__device__ __forceinline__ void AffineRowMost(const float* x, std::uint32_t k, std::uint32_t* most,
                                              const std::uint32_t* order = nullptr) {
  const std::uint32_t k4 = k / 4U;
  std::uint32_t m = 0U;
  if (order == nullptr) {
    const auto* xp = reinterpret_cast<const uint4*>(x);
#pragma unroll 4
    for (std::uint32_t i = threadIdx.x; i < k4; i += blockDim.x) {
      const uint4 v = xp[i];
      m = max(m, max(max(v.x & 0x7FFFFFFFU, v.y & 0x7FFFFFFFU),
                     max(v.z & 0x7FFFFFFFU, v.w & 0x7FFFFFFFU)));
    }
  } else {
    const auto* op = reinterpret_cast<const uint4*>(order);
#pragma unroll 4
    for (std::uint32_t i = threadIdx.x; i < k4; i += blockDim.x) {
      const uint4 o = __ldg(op + i);
      const float f0 = o.x < k ? x[o.x] : 0.0f;
      const float f1 = o.y < k ? x[o.y] : 0.0f;
      const float f2 = o.z < k ? x[o.z] : 0.0f;
      const float f3 = o.w < k ? x[o.w] : 0.0f;
      m = max(m, max(max(__float_as_uint(f0) & 0x7FFFFFFFU, __float_as_uint(f1) & 0x7FFFFFFFU),
                     max(__float_as_uint(f2) & 0x7FFFFFFFU, __float_as_uint(f3) & 0x7FFFFFFFU)));
    }
  }
  m = __reduce_max_sync(0xFFFFFFFFU, m);
  if ((threadIdx.x & 31U) == 0U) atomicMax(most, m);
}

// Word wq (0 to 15) of a chunk in a lane's fragment order: pair slot
// ((gs kWpl + rem % kWpl) 4 + rem / kWpl) of the chunk's 16, where gs is the
// word's group and rem its word in the group (kWpl a lane's words of a
// group): lane q then reads the 16 bytes at slot i 4 + q for its word i.
template <int kP>
__device__ __forceinline__ std::uint32_t AffineWordSlot(std::uint32_t wq) {
  constexpr std::uint32_t kWpl = 4U / kP;
  constexpr std::uint32_t kGroupWords = 16U / kP;
  const std::uint32_t gs = wq / kGroupWords;
  const std::uint32_t rem = wq % kGroupWords;
  return (((gs * kWpl) + (rem % kWpl)) * 4U) + (rem / kWpl);
}

// The prepared input (launch.h AffinePreparedBytes) of `inputs` inputs of
// `rows` rows: parts[in][column][chunk][16 slots] (columns t kParts + e), sums[in][row][k / 32] and
// scales[in][row].
struct AffinePrepared {
  uint4* parts;
  float* sums;
  float* scales;
  float* ws_partials;
  int* ws_ready;
  std::uint64_t parts_per_input;  // uint4s
  std::uint32_t sums_per_row;     // floats
};
// (launch.h's AffinePreparedBytes regions, which are host-only.)
__device__ __forceinline__ AffinePrepared AffinePreparedAt(void* base, std::uint32_t k,
                                                           std::uint32_t rows,
                                                           std::uint32_t inputs) {
  const auto align = [](std::uint64_t b) { return (b + 255U) / 256U * 256U; };
  auto* bytes = static_cast<std::uint8_t*>(base);
  const std::uint64_t each = std::uint64_t{rows} * k * 4U;  // AffinePreparedPartsBytes
  const std::uint64_t parts = align(inputs * each);
  const std::uint64_t sums = align(std::uint64_t{inputs} * rows * (k / 32U) * 4U);
  const std::uint64_t scales = align(std::uint64_t{inputs} * rows * 4U);
  const std::uint64_t ws_partials =
      align(static_cast<std::uint64_t>(kAffinePersistMaxCtas) * 128U * rows * 4U);
  return {.parts = reinterpret_cast<uint4*>(bytes),
          .sums = reinterpret_cast<float*>(bytes + parts),
          .scales = reinterpret_cast<float*>(bytes + parts + sums),
          .ws_partials = reinterpret_cast<float*>(bytes + parts + sums + scales),
          .ws_ready = reinterpret_cast<int*>(bytes + parts + sums + scales + ws_partials),
          .parts_per_input = each / 16U,
          .sums_per_row = k / 32U};
}

// F11-2d: an affine tensor-core product's input prepared once for every
// block of the product (which otherwise each split all of it): a block a
// stretch of kAffinePrepareChunks chunks of one input row (y) of one input
// (z). Each value is the same as the product's own convert computes: the
// row's F16 scale from its largest |x| over all of K (each block finds it),
// the parts of each word of eight values (InputPart), and each group's sum
// of the scaled values, its words' sums joined over adjacent lanes in the
// same order.
inline constexpr std::uint32_t kAffinePrepareChunks = 8;
template <class T>
__host__ __device__ constexpr std::uint32_t AffinePrepareBlockThreads() {
  return (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, Half1>) ? 32U : kAffineWarps * 32U;
}
template <class T>
__host__ __device__ constexpr std::uint32_t AffinePrepareBlockChunks() {
  return (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, Half1>) ? 2U : kAffinePrepareChunks;
}
template <class T, int kP, bool kOffset>
__global__ void __launch_bounds__(AffinePrepareBlockThreads<T>())
    AffinePrepareKernel(const float* x, const float* x2, std::uint64_t x_stride, std::uint32_t k,
                        std::uint32_t rows, void* out, const std::uint32_t* order,
                        const std::uint32_t* order2, const std::uint32_t* order3 = nullptr,
                        const std::uint32_t* order4 = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kParts = Element2<T>::kParts;
  constexpr bool kScaled = std::is_same_v<T, __half>;
  constexpr std::uint32_t kGroupWords = 16U / kP;
  constexpr std::uint32_t kPrepThreads = AffinePrepareBlockThreads<T>();
  constexpr std::uint32_t kPrepChunks = AffinePrepareBlockChunks<T>();
  static_assert((kPrepChunks * 16U) % kPrepThreads == 0, "whole warps a group");
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t in = blockIdx.z;
  const std::uint32_t chunks = k / kAffineChunk;
  const AffinePrepared to = AffinePreparedAt(out, k, rows, gridDim.z);
  const float* const x_base = (in == 0U ? x : x2);
  const float* const xr = x_base + (static_cast<std::uint64_t>(t) * x_stride);
  const std::uint32_t* const ord =
      (in == 0U ? order : (in == 1U ? order2 : (in == 2U ? order3 : order4)));
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();  // x is the previous kernel's
  asm volatile("" : : : "memory");
  // The product may launch now: it waits for this grid's writes before it
  // reads any of them (its own cudaGridDependencySynchronize).
  cudaTriggerProgrammaticLaunchCompletion();
#endif
  if constexpr (!std::is_same_v<T, Half1> &&
                !(std::is_same_v<T, __nv_bfloat16> && (!kOffset || kP == 2))) {
    if (blockIdx.x == 0U && blockIdx.y == 0U && blockIdx.z == 0U) {
      for (std::uint32_t i = threadIdx.x; i < kAffinePersistMaxCtas; i += kPrepThreads) {
        to.ws_ready[i] = 0;
      }
    }
  }
  const std::uint32_t c_begin = blockIdx.x * kPrepChunks;
  const std::uint32_t c_end = min(c_begin + kPrepChunks, chunks);
  float scale = 1.0f;
  if constexpr (kScaled) {
    __shared__ std::uint32_t most;
    if (threadIdx.x == 0U) most = 0U;
    __syncthreads();
    AffineRowMost(xr, k, &most, ord);
    __syncthreads();
    scale = AffineScaleOfMost(most);
    if (blockIdx.x == 0U && threadIdx.x == 0U) to.scales[(in * rows) + t] = scale;
  }
  for (std::uint32_t item = (c_begin * 16U) + threadIdx.x; item - threadIdx.x < c_end * 16U;
       item += kPrepThreads) {
    const std::uint32_t cc = item / 16U;
    const std::uint32_t wq = item % 16U;
    const bool valid = cc < c_end;
    float v[8] = {};
    if (valid) {
      const std::uint32_t base_k = (cc * kAffineChunk) + (8U * wq);
      if (ord == nullptr) {
        const auto* xp = reinterpret_cast<const float4*>(xr + base_k);
        const float4 v0 = xp[0];
        const float4 v1 = xp[1];
        v[0] = v0.x;
        v[1] = v0.y;
        v[2] = v0.z;
        v[3] = v0.w;
        v[4] = v1.x;
        v[5] = v1.y;
        v[6] = v1.z;
        v[7] = v1.w;
      } else {
        const auto* op = reinterpret_cast<const uint4*>(ord + base_k);
        const uint4 o0 = __ldg(op);
        const uint4 o1 = __ldg(op + 1);
        v[0] = o0.x < k ? xr[o0.x] : 0.0f;
        v[1] = o0.y < k ? xr[o0.y] : 0.0f;
        v[2] = o0.z < k ? xr[o0.z] : 0.0f;
        v[3] = o0.w < k ? xr[o0.w] : 0.0f;
        v[4] = o1.x < k ? xr[o1.x] : 0.0f;
        v[5] = o1.y < k ? xr[o1.y] : 0.0f;
        v[6] = o1.z < k ? xr[o1.z] : 0.0f;
        v[7] = o1.w < k ? xr[o1.w] : 0.0f;
      }
      if constexpr (kScaled) {
#pragma unroll
        for (int l = 0; l < 8; ++l) v[l] *= scale;
      }
    }
    uint4* const parts = to.parts + (in * to.parts_per_input);
#pragma unroll
    for (std::uint32_t e = 0; e < kParts; ++e) {
      std::uint32_t o[4];
      InputPart<T>(v, e, o);
      const std::uint32_t col = (t * kParts) + e;
      if (valid)
        parts[(((static_cast<std::uint64_t>(col) * chunks) + cc) * 16U) + AffineWordSlot<kP>(wq)] =
            make_uint4(o[0], o[1], o[2], o[3]);
    }
    if constexpr (kOffset) {
      float sum = v[0];
#pragma unroll
      for (int e = 1; e < 8; ++e) sum += v[e];
#pragma unroll
      for (std::uint32_t o = 1; o < kGroupWords; o *= 2U)
        sum += __shfl_xor_sync(0xFFFFFFFFU, sum, static_cast<int>(o));
      if (valid && wq % kGroupWords == 0U)
        to.sums[(((in * rows) + t) * to.sums_per_row) + (cc * kP) + (wq / kGroupWords)] = sum;
    }
  }
#else
  (void)x;
  (void)x2;
  (void)x_stride;
  (void)k;
  (void)rows;
  (void)out;
  (void)order;
  (void)order2;
  __trap();
#endif
}

// kGlu: gate (a.w) and up (a.w2), each a warp of its own beside the
// other's (the up's reads a.x2 when set), joined through shared memory;
// kOffset: the weights carry biases (the input's sums are needed); kNt: n-tiles of
// columns, column c the part c % kParts of input row c / kParts; kP:
// groups a chunk of kAffineChunk values (1, 2 or 4: groups of 128 or more,
// 64, 32). A lane reads each group's words at q: the chunk's mma steps
// take one group each, which then takes its scale.
// kInput: where the input's parts come from. kAffineInputOwn: each block
// stages and converts its own (xrows, sub). F11-2d: the parts, group sums
// and row scales were prepared once for every block (AffinePrepareKernel,
// in a.prepared), and nothing is staged or converted here (xrows 0, sub 4):
// kAffineInputRing copies each stage's parts and sums with its codes
// (cp.async, a ring of kStages beside them); kAffineInputGlobal reads each
// lane's from global memory (L2) as its chunk is summed.
template <class T, int kMt, int kNt, int kP, bool kGlu, bool kOffset, int kInput>
__global__ void __launch_bounds__(kAffineWarps * 32)
    AffineVectorKernel(const Args a, const std::uint32_t split, const std::uint32_t xrows,
                       const std::uint32_t sub) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kWays = kGlu ? 2U : 1U;  // warps a tile and split part
  constexpr std::uint32_t kParts = Element2<T>::kParts;
  constexpr int kStages = kAffineStages;
  constexpr std::uint32_t kStageChunks = kAffineStageChunks;
  constexpr std::uint32_t kSumSlots = 16U;
  constexpr int kRows = 2 * kMt;  // weight rows a lane: g + 8 r
  constexpr std::uint32_t kTileRows = 16U * kMt;
  constexpr int kWpl = 4 / kP;  // a lane's code words of a group in a chunk
  constexpr std::uint32_t kGroupBytes = kAffineChunkBytes / kP;
  constexpr std::uint32_t kPitch = kAffinePitch;
  constexpr std::uint32_t kStageBytes = kTileRows * kPitch;
  constexpr std::uint32_t kCols = (8U * kNt) + 1U;  // a row's sums in shared memory, padded
  static_assert(kAffineStageChunks == 4, "a stage's chunks are the lanes q");
  static_assert(kTileRows * kCols * 4U <= kStages * kStageBytes, "the sums fit in the stages");
  // F11-3: every warp's sums, then (a cluster) each tile's rows' sums.
  static_assert((kAffineWarps * kTileRows * kCols * 4U) +
                        (kAffineWarps * kMaxVectorRows * kTileRows * kWays * 4U) <=
                    kAffineWarps * kStages * kStageBytes,
                "a cluster's sums fit in the stages");
  extern __shared__ __align__(16) std::uint8_t affine_shared[];

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;
  const std::uint32_t kw = warp % split;
  const std::uint32_t op = (warp / split) % kWays;  // a GLU's gate (0) or up (1)
  const std::uint32_t n0 =
      ((blockIdx.x * (kAffineWarps / (split * kWays))) + (warp / (split * kWays))) * kTileRows;
  const std::uint32_t chunks = a.w.k / kAffineChunk;
  // Split parts start on even chunks (a row's 128-byte lines). F11-3: a
  // cluster's blocks (gridDim.y, one cluster a tile group) take consecutive
  // runs of the split parts, block y parts y * split to y * split + split - 1.
  const std::uint32_t pairs = (chunks + 1U) / 2U;
  const std::uint32_t parts_all = split * gridDim.y;
  const std::uint32_t part0 = blockIdx.y * split;
  const auto part_begin = [&](std::uint32_t s) {
    return min(2U * (((part0 + s) * pairs) / parts_all), chunks);
  };
  const std::uint32_t c = part_begin(kw);
  const std::uint32_t c_end = n0 < a.outputs ? part_begin(kw + 1U) : c;
  const std::uint32_t stages = (c_end - c + kStageChunks - 1U) / kStageChunks;
  // The block's stages: its longest split part's (every warp takes part in
  // each stage's copies and barrier).
  std::uint32_t block_stages = 0;
  for (std::uint32_t s = 0; s < split; ++s)
    block_stages =
        max(block_stages, (part_begin(s + 1U) - part_begin(s) + kStageChunks - 1U) / kStageChunks);

  // By value: a reference chosen at run time would read the parameters
  // through a local copy of them.
  const Operand p = op == 0U ? a.w : a.w2;
  const std::uint32_t first = op == 0U ? a.first : a.first2;
  std::uint32_t row[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r)  // rows past the outputs read the last one; dropped
    row[r] = first + min(n0 + g + (8U * static_cast<std::uint32_t>(r)), a.outputs - 1U);
  const auto group_of = [&](std::uint32_t chunk, int sub) {
    if constexpr (kP == 1) {
      return p.group == kAffineChunk ? chunk : ((chunk * kAffineChunk) / p.group);
    }
    return ((chunk * kAffineChunk) / p.group) + static_cast<std::uint32_t>(sub);
  };

  // A stage's copies: lane / 16 picks the row of each pair, lane % 16 its
  // 16 bytes of the row's run (chunk (lane % 16) / 4).
  std::uint8_t* const staged = affine_shared + (warp * kStages * kStageBytes);
  constexpr std::uint32_t kCopyRowsPerIter = 2U;
  const std::uint32_t copy_row = lane >> 4U;
  const std::uint32_t copy_byte = (lane & 15U) * 16U;
  // The input rows below xrows, staged for the block: [stage][split part]
  // [row][a stage's 512 values], 16 bytes a thread a part and row.
  constexpr std::uint32_t kXStage = kAffineStageChunks * kAffineChunk;  // values
  static_assert(kAffineWarps * 32 * 4 == kXStage, "a thread copies 16 bytes of a staged row");
  float* const xs =
      reinterpret_cast<float*>(affine_shared + (kAffineWarps * kStages * kStageBytes));
  // The inputs split into their parts, once a block, for sub chunks at a
  // time: [input][split part][column][sub chunks' 16 words], a word's four
  // pairs (16 bytes) in a lane's fragment order (slot ((chunk * 4 + i) * 4
  // + q), i the lane's word of the chunk, XOR 4 in odd columns so a read's
  // eight lanes of a bank cycle take distinct banks); then (kOffset) each
  // group's input sum, [input][split part][row][a stage's 16 groups].
  const std::uint32_t inputs =
      ((a.x2 != nullptr && a.x2 != a.x) || (a.order2 != nullptr && a.order2 != a.order)) ? 2U : 1U;
  const std::uint32_t cols = a.rows * kParts;
  const std::uint32_t sub_eff = (kInput == kAffineInputRing) ? kStageChunks : sub;
  const std::uint32_t sub_words = sub_eff * 16U;
  // kPrepared: both in a ring of kStages, [stage][input]...
  constexpr bool kPrepared = kInput != kAffineInputOwn;
  // Ring slots of parts and sums: kStages (ring), one (each block's own:
  // sub chunks), none (global).
  constexpr std::uint32_t kRing = kInput == kAffineInputRing  ? kStages
                                  : kInput == kAffineInputOwn ? 1U
                                                              : 0U;
  const std::uint32_t ring_parts = inputs * split * cols * sub_words;  // uint4s a ring slot
  const std::uint32_t ring_sums = kOffset ? inputs * split * a.rows * kSumSlots : 0U;  // floats
  uint4* const xsplit = reinterpret_cast<uint4*>(xs + (kStages * split * xrows * kXStage));
  float* const xsum = reinterpret_cast<float*>(xsplit + (kRing * ring_parts));
  // F16 (AffineScaleBytes): each input row's power-of-two scale, [input][row].
  constexpr bool kScaled = std::is_same_v<T, __half>;
  float* const xscale = xsum + (kRing * ring_sums);
  const std::uint32_t self = kGlu && inputs == 2U ? op : 0U;
  // This warp's input and split part's parts and sums (of the stage being
  // summed: the ring slot's, kPrepared).
  const uint4* bsplit = xsplit + (((self * split) + kw) * cols * sub_words);
  const float* bsum = xsum + (((self * split) + kw) * a.rows * kSumSlots);
  const AffinePrepared prepared =
      kPrepared ? AffinePreparedAt(a.prepared, a.w.k, a.rows, inputs) : AffinePrepared{};
  // kAffineInputGlobal: this warp's input's prepared parts and sums.
  const uint4* const gparts = prepared.parts + (self * prepared.parts_per_input);
  const float* const gsums = prepared.sums + (self * a.rows * prepared.sums_per_row);
  // Chunks u0 to u0 + sub - 1 of stage st, every input's, split part's and
  // row's: a thread a word of eight values, a group's words in adjacent
  // lanes (its sum reduced over them in a fixed order). Each row's parts
  // and sums depend on its own values only.
  const auto convert = [&](std::uint32_t st, std::uint32_t u0) {
    const std::uint32_t total = inputs * split * a.rows * sub_words;  // a multiple of 16
    for (std::uint32_t base = 0; base + (warp * 32U) < total; base += kAffineWarps * 32U) {
      const std::uint32_t item = base + threadIdx.x;
      const bool live = item < total;
      const std::uint32_t wl = item % sub_words;
      std::uint32_t rest = item / sub_words;
      const std::uint32_t t = rest % a.rows;
      rest /= a.rows;
      const std::uint32_t sp = rest % split;
      const std::uint32_t in = rest / split;
      const std::uint32_t uu = u0 + (wl / 16U);  // the chunk of the stage
      const std::uint32_t wq = wl % 16U;         // the word of the chunk
      const std::uint32_t cc = part_begin(sp) + (st * kAffineStageChunks) + uu;
      const bool valid = live && cc < part_begin(sp + 1U);
      float v[8] = {};
      if (valid) {
        float4 v0;
        float4 v1;
        if (in == 0U && t < xrows) {
          const auto* xp = reinterpret_cast<const float4*>(
              xs + ((((((st % kStages) * split) + sp) * xrows) + t) * kXStage) +
              (uu * kAffineChunk) + (8U * wq));
          v0 = xp[0];
          v1 = xp[1];
        } else {
          const auto* xp = reinterpret_cast<const float4*>(
              (in == 0U ? a.x : a.x2) + (static_cast<std::uint64_t>(t) * a.x_stride) +
              (cc * kAffineChunk) + (8U * wq));
          v0 = xp[0];
          v1 = xp[1];
        }
        v[0] = v0.x;
        v[1] = v0.y;
        v[2] = v0.z;
        v[3] = v0.w;
        v[4] = v1.x;
        v[5] = v1.y;
        v[6] = v1.z;
        v[7] = v1.w;
        if constexpr (kScaled) {
          const float scale = xscale[(in * a.rows) + t];
#pragma unroll
          for (int l = 0; l < 8; ++l) v[l] *= scale;
        }
      }
      constexpr std::uint32_t kGroupWords = 16U / kP;
      const std::uint32_t gs = wq / kGroupWords;
      const std::uint32_t rem = wq % kGroupWords;
      const std::uint32_t slot =
          (((((uu - u0) * 4U) + (gs * kWpl) + (rem % kWpl)) * 4U) + (rem / kWpl));
      uint4* const to = xsplit + (((in * split) + sp) * cols * sub_words);
#pragma unroll
      for (std::uint32_t e = 0; e < kParts; ++e) {
        std::uint32_t out[4];
        InputPart<T>(v, e, out);
        const std::uint32_t col = (t * kParts) + e;
        if (valid)
          to[(col * sub_words) + (slot ^ ((col & 1U) * 4U))] =
              make_uint4(out[0], out[1], out[2], out[3]);
      }
      if constexpr (kOffset) {
        float sum = v[0];
#pragma unroll
        for (int e = 1; e < 8; ++e) sum += v[e];
#pragma unroll
        for (std::uint32_t o = 1; o < kGroupWords; o *= 2U)
          sum += __shfl_xor_sync(0xFFFFFFFFU, sum, static_cast<int>(o));
        if (valid && rem == 0U)
          xsum[(((((in * split) + sp) * a.rows) + t) * 16U) + (uu * kP) + gs] = sum;
      }
    }
  };
  const auto issue_x = [&](std::uint32_t st) {
    if (st >= block_stages) return;
    const std::uint32_t at = threadIdx.x * 4U;  // values; kAffineWarps * 32 * 4 = kXStage
    for (std::uint32_t s = 0; s < split; ++s) {
      const std::uint32_t c0 = part_begin(s) + (st * kAffineStageChunks);
      if (c0 + (at / kAffineChunk) >= part_begin(s + 1U)) continue;
      for (std::uint32_t t = 0; t < xrows; ++t)
        CpAsync16(xs + (((((st % kStages) * split) + s) * xrows) + t) * kXStage + at,
                  a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (c0 * kAffineChunk) + at);
    }
  };
  // kPrepared: stage st's parts and sums of every input and split part, into
  // ring slot st % kStages (each column's 4 chunks are 64 contiguous 16-byte
  // slots; odd columns' slots XOR 4 as convert writes them).
  const auto issue_prepared = [&](std::uint32_t st) {
    if (st >= block_stages) return;
    const std::uint32_t chunks_all = a.w.k / kAffineChunk;
    constexpr std::uint32_t kSlotWords = 64U;
    constexpr std::uint32_t kSlotShift = 6U;
    uint4* const to = xsplit + ((st % kStages) * ring_parts);
    const bool single_sp_in = (split == 1U) && (inputs == 1U);
    const std::uint32_t c_sp0 = part_begin(0U);
    const std::uint32_t c_sp1 = part_begin(1U);
    for (std::uint32_t i = threadIdx.x; i < ring_parts; i += kAffineWarps * 32U) {
      const std::uint32_t j = i & (kSlotWords - 1U);
      const std::uint32_t col = single_sp_in ? (i >> kSlotShift) : ((i >> kSlotShift) % cols);
      const std::uint32_t sp = single_sp_in ? 0U : (((i >> kSlotShift) / cols) % split);
      const std::uint32_t in = single_sp_in ? 0U : ((i >> kSlotShift) / (cols * split));
      const std::uint32_t cc =
          (single_sp_in ? c_sp0 : part_begin(sp)) + (st * kStageChunks) + (j >> 4U);
      if (cc >= (single_sp_in ? c_sp1 : part_begin(sp + 1U))) continue;
      CpAsync16Ca(to + (i - j) + (j ^ ((col & 1U) * 4U)),
                  prepared.parts + (in * prepared.parts_per_input) +
                      (((static_cast<std::uint64_t>(col) * chunks_all) + cc) * 16U) + (j & 15U));
    }
    if constexpr (kOffset) {
      constexpr std::uint32_t kSumShift = 4U;
      float* const sums_to = xsum + ((st % kStages) * ring_sums);
      for (std::uint32_t i = threadIdx.x; i < ring_sums; i += kAffineWarps * 32U) {
        const std::uint32_t j = i & (kSumSlots - 1U);
        const std::uint32_t t = single_sp_in ? (i >> kSumShift) : ((i >> kSumShift) % a.rows);
        const std::uint32_t sp = single_sp_in ? 0U : (((i >> kSumShift) / a.rows) % split);
        const std::uint32_t in = single_sp_in ? 0U : ((i >> kSumShift) / (a.rows * split));
        const std::uint32_t cc =
            (single_sp_in ? c_sp0 : part_begin(sp)) + (st * kStageChunks) + (j / kP);
        if (j >= kStageChunks * kP || cc >= (single_sp_in ? c_sp1 : part_begin(sp + 1U))) continue;
        CpAsync4(sums_to + i, prepared.sums + (((in * a.rows) + t) * prepared.sums_per_row) +
                                  (cc * kP) + (j % kP));
      }
    }
  };
  const std::uint8_t* copy_src[kTileRows / kCopyRowsPerIter];
#pragma unroll
  for (std::uint32_t i = 0; i < kTileRows / kCopyRowsPerIter; ++i) {
    const std::uint32_t lr = (kCopyRowsPerIter * i) + copy_row;
    const std::uint32_t out = min(n0 + lr, a.outputs - 1U);
    copy_src[i] = p.data + ((first + out) * static_cast<std::uint64_t>(p.row_bytes)) + copy_byte;
  }
  const auto issue_codes = [&](std::uint32_t st) {
    const std::uint32_t c0 = c + (st * kStageChunks);
    if (st < stages && c0 + (copy_byte / kAffineChunkBytes) < c_end) {
      std::uint8_t* to = staged + ((st % kStages) * kStageBytes);
      const std::uint64_t k_off = static_cast<std::uint64_t>(c0) * kAffineChunkBytes;
#pragma unroll
      for (std::uint32_t i = 0; i < kTileRows / kCopyRowsPerIter; ++i) {
        const std::uint32_t lr = (kCopyRowsPerIter * i) + copy_row;
        CpAsync16(to + (lr * kPitch) + (copy_byte ^ AffineSwizzle<kP>(lr)), copy_src[i] + k_off);
      }
#if __CUDA_ARCH__ >= 900
      if ((copy_byte & 127U) == 0U && st + 1U < stages) {
        const std::uint32_t c_next = c0 + kStageChunks;
        if (c_next + (copy_byte / kAffineChunkBytes) < c_end) {
          const std::uint64_t k_off_next = static_cast<std::uint64_t>(c_next) * kAffineChunkBytes;
#pragma unroll
          for (std::uint32_t i = 0; i < kTileRows / kCopyRowsPerIter; ++i) {
            asm volatile("prefetch.global.L2 [%0];" : : "l"(copy_src[i] + k_off_next));
          }
        }
      }
#endif
    }
  };
  const auto issue = [&](std::uint32_t st) {
    issue_codes(st);
    if constexpr (kInput == kAffineInputRing) {
      issue_prepared(st);
    } else if constexpr (kInput == kAffineInputOwn) {
      issue_x(st);
    }
    CpAsyncCommit();
  };
  // A stage's groups: lane q loads chunk q's for its rows; the lanes of its
  // row read them by shuffle. For kP >= 2 with 16-bit scales/biases (MLX g64/g32),
  // hoist alignment checks and per-row base pointers outside the stage loop.
  // For kP == 4 (group_size = 32) with 16-bit scales and no biases (zero-point
  // or plain symmetric), pack all 4 groups' scales into one coalesced uint2 load
  // and all 4 zero points into one uint16_t load.
  const std::uint8_t scale_elem = p.scale_type & kAffineScaleElement;
  const std::uint8_t p_elem = scale_elem;
  const bool p_has_zp = (p.scale_type & kAffineZeroPoint) != 0;
  const bool p_has_zp_buf = p_has_zp && p.biases != nullptr;
  const bool p_sym_zp = p_has_zp && p.biases == nullptr;
  const std::uint64_t p_zero_row = (((p.k / p.group) * 4U) + 7U) / 8U;
  const bool fast_g32_groups =
      (kP == 4) && !kOffset && (p_elem != 3U) &&
      ((reinterpret_cast<std::uintptr_t>(p.scales) & 7U) == 0U) &&
      ((p.scale_row_bytes & 7U) == 0U) &&
      (!p_has_zp_buf ||
       (((reinterpret_cast<std::uintptr_t>(p.biases) & 1U) == 0U) && ((p_zero_row & 1U) == 0U)));
  const bool pair16 =
      (kP >= 2) && (scale_elem != 3U) && ((p.scale_type & kAffineZeroPoint) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(p.scales) & 3U) == 0U) &&
      ((p.scale_row_bytes & 3U) == 0U) &&
      (p.biases == nullptr || ((reinterpret_cast<std::uintptr_t>(p.biases) & 3U) == 0U));
  const std::uint8_t* scale_row_ptr[kRows];
  const std::uint8_t* bias_row_ptr[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const std::uint64_t off =
        static_cast<std::uint64_t>(row[r]) * static_cast<std::uint64_t>(p.scale_row_bytes);
    scale_row_ptr[r] = p.scales + off;
    bias_row_ptr[r] =
        p.biases != nullptr
            ? (p.biases + (p_has_zp ? static_cast<std::uint64_t>(row[r]) * p_zero_row : off))
            : nullptr;
  }
  const bool fast_g128_group = (kP == 1) && (p.group == kAffineChunk);
  const std::uint32_t scale_stride = (scale_elem == 3U) ? 4U : 2U;
  const auto prefetch_groups = [&](std::uint32_t st) {
#if __CUDA_ARCH__ >= 900
    if (q == 0U && st < stages && (st == 0U || (st & 3U) == 0U)) {
      const std::uint32_t cc = c + (st * kStageChunks);
      if (cc < c_end) {
        const std::uint64_t g_off = static_cast<std::uint64_t>(group_of(cc, 0)) * scale_stride;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          asm volatile("prefetch.global.L2 [%0];" : : "l"(scale_row_ptr[r] + g_off));
          if (!p_has_zp && bias_row_ptr[r] != nullptr) {
            asm volatile("prefetch.global.L2 [%0];" : : "l"(bias_row_ptr[r] + g_off));
          }
        }
      }
    }
#else
    (void)st;
#endif
  };
  const auto load_groups = [&](std::uint32_t st, AffineGroupBits(&gb)[kRows][kP]) {
    const std::uint32_t cc = c + (st * kStageChunks) + q;
    if (q < kStageChunks && st < stages && cc < c_end) {
      if constexpr (kP == 1) {
        if (fast_g128_group) {
          const std::uint64_t s_off = static_cast<std::uint64_t>(cc) * scale_stride;
          const std::uint64_t z_off = static_cast<std::uint64_t>(cc >> 1U);
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            gb[r][0].scale = AffineScalarBits(scale_row_ptr[r] + s_off, scale_elem);
            if (p_has_zp_buf) {
              gb[r][0].extra = __ldg(bias_row_ptr[r] + z_off);
            } else if (!p_has_zp && bias_row_ptr[r] != nullptr) {
              gb[r][0].extra = AffineScalarBits(bias_row_ptr[r] + s_off, scale_elem);
            } else {
              gb[r][0].extra = 0U;
            }
          }
          return;
        }
      }
      if constexpr (kP == 4 && !kOffset) {
        if (fast_g32_groups) {
          const std::uint32_t g0 = group_of(cc, 0);
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            const std::uint64_t at =
                (row[r] * static_cast<std::uint64_t>(p.scale_row_bytes)) + (g0 * 2U);
            const uint2 sc = __ldg(reinterpret_cast<const uint2*>(p.scales + at));
            gb[r][0].scale = sc.x;
            gb[r][1].scale = sc.y;
            gb[r][0].extra =
                p_has_zp_buf
                    ? static_cast<std::uint32_t>(__ldg(reinterpret_cast<const std::uint16_t*>(
                          p.biases + (row[r] * p_zero_row) + (g0 / 2U))))
                    : 0U;
          }
          return;
        }
      }
      if (pair16) {
        const std::uint64_t g_off = static_cast<std::uint64_t>(group_of(cc, 0)) * 2U;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          const std::uint8_t* const sp_base = scale_row_ptr[r] + g_off;
          const std::uint8_t* const bp_base =
              bias_row_ptr[r] != nullptr ? (bias_row_ptr[r] + g_off) : nullptr;
#pragma unroll
          for (int s = 0; s < kP; s += 2) {
            const std::uint32_t sp =
                __ldg(reinterpret_cast<const std::uint32_t*>(sp_base + (s * 2U)));
            gb[r][s].scale = sp & 0xFFFFU;
            gb[r][s + 1].scale = sp >> 16U;
            if (bp_base != nullptr) {
              const std::uint32_t bp =
                  __ldg(reinterpret_cast<const std::uint32_t*>(bp_base + (s * 2U)));
              gb[r][s].extra = bp & 0xFFFFU;
              gb[r][s + 1].extra = bp >> 16U;
            } else {
              gb[r][s].extra = 0U;
              gb[r][s + 1].extra = 0U;
            }
          }
        }
      } else {
#pragma unroll
        for (int r = 0; r < kRows; ++r)
#pragma unroll
          for (int s = 0; s < kP; ++s) gb[r][s] = AffineGroupLoad(p, row[r], group_of(cc, s));
      }
    }
  };

  float acc[kMt][kNt][4];
#pragma unroll
  for (int m = 0; m < kMt; ++m)
#pragma unroll
    for (int j = 0; j < kNt; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[m][j][e] = 0.0f;

  // One chunk, from its staged bytes (at): each group in order, its words in
  // K order; each column's sums depend on neither the staging nor the other
  // columns.
  const auto sum_chunk = [&](std::uint32_t cc, const std::uint8_t* at, std::uint32_t u,
                             const AffineGroupBits(&gb)[kRows][kP]) {
    std::uint32_t w[kRows][4];
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll
      for (int s = 0; s < kP; ++s) {
        const std::uint32_t lr = g + (8U * static_cast<std::uint32_t>(r));
        LoadSharedWords<kWpl>(at + (lr * kPitch) +
                                  ((u * kAffineChunkBytes + (s * kGroupBytes) + (q * kWpl * 4U)) ^
                                   AffineSwizzle<kP>(lr)),
                              &w[r][s * kWpl]);
      }
    std::uint32_t packed_sc[kRows][2];
    std::uint32_t packed_zp[kRows];
    if constexpr (kP == 4 && !kOffset) {
      if (fast_g32_groups) {
        const auto from = static_cast<int>((g << 2U) | u);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          packed_sc[r][0] = __shfl_sync(0xFFFFFFFFU, gb[r][0].scale, from);
          packed_sc[r][1] = __shfl_sync(0xFFFFFFFFU, gb[r][1].scale, from);
          packed_zp[r] = p_has_zp_buf ? __shfl_sync(0xFFFFFFFFU, gb[r][0].extra, from)
                                      : (p_sym_zp ? 0x8888U : 0U);
        }
      }
    }
#pragma unroll
    for (int s = 0; s < kP; ++s) {
      if constexpr (kP == 4 && !kOffset && kMt == 1) {
        if (fast_g32_groups && p_elem == 2U && p_has_zp) {
          const std::uint32_t sb0 =
              (s & 1) != 0 ? (packed_sc[0][s >> 1] >> 16U) : (packed_sc[0][s >> 1] & 0xFFFFU);
          const std::uint32_t sb1 =
              (s & 1) != 0 ? (packed_sc[1][s >> 1] >> 16U) : (packed_sc[1][s >> 1] & 0xFFFFU);
          if (__all_sync(0xFFFFFFFFU,
                         (p_sym_zp || (packed_zp[0] == 0x8888U && packed_zp[1] == 0x8888U)) &&
                             Bf16ScaleExactInF16(sb0) && Bf16ScaleExactInF16(sb1))) {
            const __half sh0 = __float2half_rn(__uint_as_float(sb0 << 16U));
            const __half sh1 = __float2half_rn(__uint_as_float(sb1 << 16U));
            const __half2 sc2_0(sh0, sh0);
            const __half2 sc2_1(sh1, sh1);
            constexpr std::uint32_t kCtr8 = Element2<T>::kMagic | 8U | (8U << 16U);
            std::uint32_t xb[kNt][4];
            const std::uint32_t slot =
                (((((u % sub) * 4U) + static_cast<std::uint32_t>(s)) * 4U) + q);
#pragma unroll
            for (int j = 0; j < kNt; ++j) {
              const std::uint32_t col = (8U * static_cast<std::uint32_t>(j)) + g;
              uint4 b = make_uint4(0U, 0U, 0U, 0U);
              if constexpr (kInput == kAffineInputGlobal) {
                if (col < cols)
                  b = gparts[(((static_cast<std::uint64_t>(col) * chunks) + cc) * 16U) +
                             (static_cast<std::uint32_t>(s) * 4U) + q];
              } else {
                if (col < cols) b = bsplit[(col * sub_words) + (slot ^ ((col & 1U) * 4U))];
              }
              xb[j][0] = b.x;
              xb[j][1] = b.y;
              xb[j][2] = b.z;
              xb[j][3] = b.w;
            }
#pragma unroll
            for (int step = 0; step < 2; ++step) {
              const int j0 = 2 * step;
              const std::uint32_t af[4] = {CodePairScaledF16(w[0][s], j0, kCtr8, sc2_0),
                                           CodePairScaledF16(w[1][s], j0, kCtr8, sc2_1),
                                           CodePairScaledF16(w[0][s], j0 + 1, kCtr8, sc2_0),
                                           CodePairScaledF16(w[1][s], j0 + 1, kCtr8, sc2_1)};
#pragma unroll
              for (int j = 0; j < kNt; ++j) AffineMma<T>(acc[0][j], af, xb[j][j0], xb[j][j0 + 1]);
            }
            continue;
          }
        }
      }
      AffineGroupValues gv[kRows];
      if constexpr (kP == 4 && !kOffset) {
        if (fast_g32_groups) {
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            const std::uint32_t sc_word = packed_sc[r][s >> 1];
            const std::uint32_t sc_bits = (s & 1) != 0 ? (sc_word >> 16U) : (sc_word & 0xFFFFU);
            gv[r].s = (p_elem == 2U)
                          ? __uint_as_float(sc_bits << 16U)
                          : __half2float(__ushort_as_half(static_cast<unsigned short>(sc_bits)));
            const std::uint32_t centre_int = p_has_zp ? ((packed_zp[r] >> (4U * s)) & 15U) : 0U;
            gv[r].centre = Element2<T>::kMagic | centre_int | (centre_int << 16U);
          }
        } else {
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            AffineGroupBits bits;
            const auto from = static_cast<int>((g << 2U) | u);
            bits.scale = __shfl_sync(0xFFFFFFFFU, gb[r][s].scale, from);
            bits.extra = __shfl_sync(0xFFFFFFFFU, gb[r][s].extra, from);
            gv[r] = AffineGroupOf<T>(p, bits, group_of(cc, s));
          }
        }
      } else {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          AffineGroupBits bits;
          const auto from = static_cast<int>((g << 2U) | u);
          bits.scale = __shfl_sync(0xFFFFFFFFU, gb[r][s].scale, from);
          bits.extra = __shfl_sync(0xFFFFFFFFU, gb[r][s].extra, from);
          if constexpr (std::is_same_v<T, __nv_bfloat16> && kOffset) {
            if (scale_elem == 2U) {
              const float sv = __uint_as_float(bits.scale << 16U);
              const float bv = (p.biases != nullptr) ? __uint_as_float(bits.extra << 16U) : 0.0f;
              // kMagic (128.0f) + 8.0f = 136.0f so (128 + q) - 136 = q - 8.
              gv[r] = {.s = sv,
                       .o = fmaf(8.0f, sv, bv),
                       .centre = Element2<__nv_bfloat16>::kMagic | 8U | (8U << 16U)};
            } else {
              gv[r] = AffineGroupOf<T>(p, bits, group_of(cc, s));
            }
          } else if constexpr ((std::is_same_v<T, Half1> || std::is_same_v<T, __nv_bfloat16>) &&
                               kP == 1 && !kOffset) {
            if (fast_g128_group && (p_elem == 1U || p_elem == 2U) && p_has_zp) {
              const float sv =
                  (p_elem == 2U)
                      ? __uint_as_float(bits.scale << 16U)
                      : __half2float(__ushort_as_half(static_cast<unsigned short>(bits.scale)));
              const std::uint32_t z =
                  p_has_zp_buf ? ((cc & 1U) != 0U ? ((bits.extra >> 4U) & 15U) : (bits.extra & 15U))
                               : 8U;
              gv[r] = {.s = sv, .o = 0.0f, .centre = Element2<T>::kMagic | z | (z << 16U)};
            } else {
              gv[r] = AffineGroupOf<T>(p, bits, group_of(cc, s));
            }
          } else {
            gv[r] = AffineGroupOf<T>(p, bits, group_of(cc, s));
          }
        }
      }
      float part[kMt][kNt][4];
#pragma unroll
      for (int m = 0; m < kMt; ++m)
#pragma unroll
        for (int j = 0; j < kNt; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) part[m][j][e] = 0.0f;
#pragma unroll
      for (int l = 0; l < kWpl; ++l) {
        const int i = (s * kWpl) + l;
        // This word's parts of this lane's column in each n-tile.
        std::uint32_t xb[kNt][4];
        const std::uint32_t u_sub = (kInput == kAffineInputRing) ? u : (u % sub_eff);
        const std::uint32_t slot = (((u_sub * 4U) + static_cast<std::uint32_t>(i)) * 4U) + q;
#pragma unroll
        for (int j = 0; j < kNt; ++j) {
          const std::uint32_t col = (8U * static_cast<std::uint32_t>(j)) + g;
          uint4 b = make_uint4(0U, 0U, 0U, 0U);
          if constexpr (kInput == kAffineInputGlobal) {
            if (col < cols)
              b = gparts[(((static_cast<std::uint64_t>(col) * chunks) + cc) * 16U) +
                         (static_cast<std::uint32_t>(i) * 4U) + q];
          } else {
            if (col < cols) b = bsplit[(col * sub_words) + (slot ^ ((col & 1U) * 4U))];
          }
          xb[j][0] = b.x;
          xb[j][1] = b.y;
          xb[j][2] = b.z;
          xb[j][3] = b.w;
        }
#pragma unroll
        for (int m = 0; m < kMt; ++m) {
#pragma unroll
          for (int step = 0; step < 2; ++step) {
            const int j0 = 2 * step;
            const std::uint32_t ca = gv[2 * m].centre;
            const std::uint32_t cb = gv[(2 * m) + 1].centre;
            const std::uint32_t wa = w[2 * m][i];
            const std::uint32_t wb = w[(2 * m) + 1][i];
            const std::uint32_t af[4] = {CodePair<T>(wa, j0, ca), CodePair<T>(wb, j0, cb),
                                         CodePair<T>(wa, j0 + 1, ca), CodePair<T>(wb, j0 + 1, cb)};
#pragma unroll
            for (int j = 0; j < kNt; ++j) AffineMma<T>(part[m][j], af, xb[j][j0], xb[j][j0 + 1]);
          }
        }
      }
      // The group's input sums for this lane's output columns 2q and 2q + 1
      // (their rows'), taken only by a row's part 0.
      float s0[kNt];
      float s1[kNt];
      if constexpr (kOffset) {
#pragma unroll
        for (int j = 0; j < kNt; ++j) {
          const std::uint32_t c0 = (8U * static_cast<std::uint32_t>(j)) + (2U * q);
          const std::uint32_t at0 =
              ((c0 / kParts) * kSumSlots) + (u * kP) + static_cast<std::uint32_t>(s);
          const std::uint32_t at1 =
              (((c0 + 1U) / kParts) * kSumSlots) + (u * kP) + static_cast<std::uint32_t>(s);
          if constexpr (kInput == kAffineInputGlobal) {
            const auto global = [&](std::uint32_t t) {
              return gsums[(t * prepared.sums_per_row) + (cc * kP) + static_cast<std::uint32_t>(s)];
            };
            s0[j] = c0 < cols ? global(c0 / kParts) : 0.0f;
            s1[j] = c0 + 1U < cols ? global((c0 + 1U) / kParts) : 0.0f;
          } else {
            s0[j] = c0 < cols ? bsum[at0] : 0.0f;
            s1[j] = c0 + 1U < cols ? bsum[at1] : 0.0f;
          }
        }
      }
#pragma unroll
      for (int m = 0; m < kMt; ++m) {
        const AffineGroupValues& ga = gv[2 * m];
        const AffineGroupValues& gb2 = gv[(2 * m) + 1];
#pragma unroll
        for (int j = 0; j < kNt; ++j) {
          float* y = acc[m][j];
          const float* pp = part[m][j];
          y[0] = fmaf(ga.s, pp[0], y[0]);
          y[1] = fmaf(ga.s, pp[1], y[1]);
          y[2] = fmaf(gb2.s, pp[2], y[2]);
          y[3] = fmaf(gb2.s, pp[3], y[3]);
          if constexpr (kOffset) {
            const std::uint32_t c0 = (8U * static_cast<std::uint32_t>(j)) + (2U * q);
            if (c0 % kParts == 0U) {
              y[0] = fmaf(ga.o, s0[j], y[0]);
              y[2] = fmaf(gb2.o, s0[j], y[2]);
            }
            if ((c0 + 1U) % kParts == 0U) {
              y[1] = fmaf(ga.o, s1[j], y[1]);
              y[3] = fmaf(gb2.o, s1[j], y[3]);
            }
          }
        }
      }
    }
  };

  // kStages - 1 stages ahead: the codes and staged inputs in shared memory,
  // the groups in registers (gq[k] is stage st + k's). Unrolled by kStages
  // so that each ring slot is a register of its own (a load is never moved
  // before its use).
  // Launched programmatically (sm_90 on), the kernel may start before the
  // previous one in the stream has finished: before the wait it only names
  // the first stage's code lines to L2 (addresses, never operand values);
  // every read of the codes, groups and inputs and every write follow it.
  AffineGroupBits gq[kStages][kRows][kP] = {};
#if __CUDA_ARCH__ >= 900
  static_assert(kStages == 2);
  if (c < c_end && (copy_byte % 128U) == 0U) {
    const std::uint64_t k_off0 = static_cast<std::uint64_t>(c) * kAffineChunkBytes;
#pragma unroll
    for (std::uint32_t i = 0; i < kTileRows / kCopyRowsPerIter; ++i) {
      asm volatile("prefetch.global.L2 [%0];" : : "l"(copy_src[i] + k_off0));
    }
  }
  prefetch_groups(0U);
  cudaGridDependencySynchronize();
  asm volatile("" : : : "memory");
  issue(0U);
  load_groups(0U, gq[0]);
#else
  asm volatile("" : : : "memory");
#pragma unroll
  for (int st = 0; st + 1 < kStages; ++st) {
    issue(static_cast<std::uint32_t>(st));
    load_groups(static_cast<std::uint32_t>(st), gq[st]);
  }
#endif
  // F16: each input row's scale 2^(15 - e), its largest |x| over all of K
  // in [2^(e - 1), 2^e) (frexpf's e), so the scaled largest is in
  // [2^14, 2^15) (a maximum, so independent of the order and of the
  // other rows); 1 for a row of zeros or one holding an infinity or NaN
  // (its output is then the F32 kernel's inf or NaN as well). Written
  // before the first stage's barrier, read by convert and the epilogue.
  // kPrepared: the prepared scales (AffinePrepareKernel's, the same values).
  if constexpr (kScaled && kPrepared) {
    if (threadIdx.x < inputs * a.rows) xscale[threadIdx.x] = prepared.scales[threadIdx.x];
  } else if constexpr (kScaled) {
    // Every thread a stretch of each row: the largest |x|'s bits (an
    // unsigned maximum orders finite values as their magnitudes and puts
    // infinities and NaNs above them), joined in shared memory.
    auto* const most = reinterpret_cast<std::uint32_t*>(xscale);
    if (threadIdx.x < inputs * a.rows) most[threadIdx.x] = 0U;
    __syncthreads();
    for (std::uint32_t it = 0; it < inputs * a.rows; ++it) {
      const std::uint32_t t = it % a.rows;
      AffineRowMost((it < a.rows ? a.x : a.x2) + (static_cast<std::uint64_t>(t) * a.x_stride),
                    a.w.k, most + it);
    }
    __syncthreads();
    if (threadIdx.x < inputs * a.rows) xscale[threadIdx.x] = AffineScaleOfMost(most[threadIdx.x]);
  }
  for (std::uint32_t st = 0; st < block_stages; st += kStages) {
#pragma unroll
    for (int k = 0; k < kStages; ++k) {
      const std::uint32_t sk = st + static_cast<std::uint32_t>(k);
      if (sk >= block_stages) break;
      CpAsyncWait<kStages - 2>();
      __syncthreads();  // stage sk is in; stage sk - 1's buffers are free
      issue(sk + kStages - 1U);
      load_groups(sk + kStages - 1U, gq[(k + kStages - 1) % kStages]);
      prefetch_groups(sk + kStages);
      const std::uint8_t* at = staged + (static_cast<std::uint32_t>(k) * kStageBytes);
      const std::uint32_t c0 = c + (sk * kStageChunks);
      if constexpr (kInput == kAffineInputRing) {  // this stage's ring slot
        bsplit = xsplit + (static_cast<std::uint32_t>(k) * ring_parts) +
                 (((self * split) + kw) * cols * sub_words);
        bsum = xsum + (static_cast<std::uint32_t>(k) * ring_sums) +
               (((self * split) + kw) * a.rows * kSumSlots);
      }
#pragma unroll 1  // one chunk's code, run kStageChunks times
      for (std::uint32_t u = 0; u < kStageChunks; ++u) {
        if (!kPrepared && u % sub == 0U) {
          if (u != 0U) __syncthreads();  // the last chunks' parts are read
          convert(sk, u);
          __syncthreads();
        }
        if (sk < stages && c0 + u < c_end) sum_chunk(c0 + u, at, u, gq[k]);
      }
    }
  }
  CpAsyncWait<0>();
#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();  // the next kernel may launch; it waits for this one's
                                              // writes
#endif

  // Fast direct-register epilogue for single-part Half1 and BF16 (both
  // zero-point and bias-mode kOffset, since sum_chunk folds ga.o * s0 into
  // acc[0][0] for kParts == 1) when kMt == 1, kNt == 1, split == 1: avoids the
  // sums SMEM roundtrip and saves one __syncthreads().
  if constexpr ((std::is_same_v<T, Half1> || std::is_same_v<T, __nv_bfloat16>) && kMt == 1 &&
                kNt == 1) {
    if (split == 1U) {
      const bool lead = op == 0U && n0 < a.outputs;
      if constexpr (kGlu) {
        float* const mine = reinterpret_cast<float*>(affine_shared);
        const std::uint32_t tile = warp / kWays;
        const auto at = [&](std::uint32_t r, std::uint32_t t, std::uint32_t wop) {
          return (((((tile * a.rows) + t) * kTileRows) + r) * kWays) + wop;
        };
        __syncthreads();
        if (n0 < a.outputs) {
          const std::uint32_t t0 = 2U * q;
          if (t0 < a.rows) {
            mine[at(g, t0, op)] = acc[0][0][0];
            mine[at(g + 8U, t0, op)] = acc[0][0][2];
          }
          if (t0 + 1U < a.rows) {
            mine[at(g, t0 + 1U, op)] = acc[0][0][1];
            mine[at(g + 8U, t0 + 1U, op)] = acc[0][0][3];
          }
        }
#if __CUDA_ARCH__ >= 900
        if (gridDim.y > 1U) {
          cg::cluster_group cluster = cg::this_cluster();
          cluster.sync();
          if (lead && cluster.block_rank() == 0U) {
            for (std::uint32_t idx = lane; idx < kTileRows * a.rows; idx += 32U) {
              const std::uint32_t r = idx % kTileRows;
              const std::uint32_t t = idx / kTileRows;
              const std::uint32_t n = n0 + r;
              if (n >= a.outputs) continue;
              float gate = mine[at(r, t, 0U)];
              float up = mine[at(r, t, 1U)];
              for (std::uint32_t b = 1U; b < gridDim.y; ++b) {
                const float* other = cluster.map_shared_rank(mine, b);
                gate += other[at(r, t, 0U)];
                up += other[at(r, t, 1U)];
              }
              a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
                  Glu(a.glu, gate * RowScale(a.w, a.first + n), up * RowScale(a.w2, a.first2 + n),
                      a.limit);
            }
          }
          cluster.sync();
          return;
        }
#else
        if (gridDim.y > 1U) __trap();
#endif
        __syncthreads();
        if (lead) {
          for (std::uint32_t idx = lane; idx < kTileRows * a.rows; idx += 32U) {
            const std::uint32_t r = idx % kTileRows;
            const std::uint32_t t = idx / kTileRows;
            const std::uint32_t n = n0 + r;
            if (n >= a.outputs) continue;
            a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
                Glu(a.glu, mine[at(r, t, 0U)] * RowScale(a.w, a.first + n),
                    mine[at(r, t, 1U)] * RowScale(a.w2, a.first2 + n), a.limit);
          }
        }
        return;
      }
#if __CUDA_ARCH__ >= 900
      if (gridDim.y > 1U) {
        float* const mine = reinterpret_cast<float*>(affine_shared);
        const auto at = [&](std::uint32_t r, std::uint32_t t) {
          return (((warp * a.rows) + t) * kTileRows) + r;
        };
        __syncthreads();
        if (lead) {
          const std::uint32_t t0 = 2U * q;
          if (t0 < a.rows) {
            mine[at(g, t0)] = acc[0][0][0];
            mine[at(g + 8U, t0)] = acc[0][0][2];
          }
          if (t0 + 1U < a.rows) {
            mine[at(g, t0 + 1U)] = acc[0][0][1];
            mine[at(g + 8U, t0 + 1U)] = acc[0][0][3];
          }
        }
        cg::cluster_group cluster = cg::this_cluster();
        cluster.sync();
        if (lead && cluster.block_rank() == 0U) {
          for (std::uint32_t idx = lane; idx < kTileRows * a.rows; idx += 32U) {
            const std::uint32_t r = idx % kTileRows;
            const std::uint32_t t = idx / kTileRows;
            if (n0 + r >= a.outputs) continue;
            float val = mine[at(r, t)];
            for (std::uint32_t b = 1U; b < gridDim.y; ++b) {
              const float* other = cluster.map_shared_rank(mine, b);
              val += other[at(r, t)];
            }
            float out_val = val * RowScale(a.w, a.first + n0 + r);
            if (a.c != nullptr)
              out_val += a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n0 + r];
            a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n0 + r] = out_val;
          }
        }
        cluster.sync();
        return;
      }
#else
      if (gridDim.y > 1U) __trap();
#endif
      if (!lead) return;
      const auto write_direct = [&](std::uint32_t r, std::uint32_t t, float val) {
        const std::uint32_t n = n0 + r;
        if (n >= a.outputs || t >= a.rows) return;
        float out_val = val * RowScale(a.w, a.first + n);
        if (a.c != nullptr) out_val += a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n];
        a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = out_val;
      };
      write_direct(g, 2U * q, acc[0][0][0]);
      write_direct(g, (2U * q) + 1U, acc[0][0][1]);
      write_direct(g + 8U, 2U * q, acc[0][0][2]);
      write_direct(g + 8U, (2U * q) + 1U, acc[0][0][3]);
      return;
    }
  }

  // Every warp's column sums to shared memory, over its own stages (each
  // warp is past them at the barrier): sums[warp][output row][column].
  float* const sums = reinterpret_cast<float*>(affine_shared);
  __syncthreads();
#pragma unroll
  for (int m = 0; m < kMt; ++m)
#pragma unroll
    for (int j = 0; j < kNt; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const std::uint32_t r = (16U * static_cast<std::uint32_t>(m)) + g + (e >= 2 ? 8U : 0U);
        const std::uint32_t col =
            (8U * static_cast<std::uint32_t>(j)) + (2U * q) + static_cast<std::uint32_t>(e & 1);
        sums[(((warp * kTileRows) + r) * kCols) + col] = acc[m][j][e];
      }
  __syncthreads();
  // A tile's first warp (a GLU's gate) writes its outputs: each column's
  // split parts in warp order, then a row's parts in order. F11-3: in a
  // cluster (gridDim.y blocks, sm_90 on) each block first leaves its rows'
  // sums (gate, then up) in its shared memory, past `sums`; block 0 of the
  // cluster then adds the blocks' sums in block order (distributed shared
  // memory) and writes the outputs, the others waiting for its reads.
  const bool lead = kw == 0U && op == 0U && n0 < a.outputs;
  const auto row_sum = [&](std::uint32_t w0, std::uint32_t r, std::uint32_t t) {
    float y = 0.0f;
#pragma unroll
    for (std::uint32_t e = 0; e < kParts; ++e) {
      const std::uint32_t col = (t * kParts) + e;
      float v = sums[(((w0 * kTileRows) + r) * kCols) + col];
      for (std::uint32_t s = 1; s < split; ++s)
        v += sums[((((w0 + s) * kTileRows) + r) * kCols) + col];
      y = e == 0 ? v : y + v;
    }
    return y;
  };
  const auto write = [&](std::uint32_t r, std::uint32_t t, float gate, float up) {
    const std::uint32_t n = n0 + r;
    float* out = a.y + (static_cast<std::uint64_t>(t) * a.y_stride) + n;
    // F16: the row's input scale undone (a power of two, exact).
    if constexpr (kScaled) gate *= InversePow2(xscale[t]);
    if constexpr (kGlu) {
      if constexpr (kScaled) up *= InversePow2(xscale[((inputs - 1U) * a.rows) + t]);
      *out =
          Glu(a.glu, gate * RowScale(a.w, a.first + n), up * RowScale(a.w2, a.first2 + n), a.limit);
    } else {
      (void)up;
      float out_val = gate * RowScale(a.w, a.first + n);
      if (a.c != nullptr) out_val += a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n];
      *out = out_val;
    }
  };
#if __CUDA_ARCH__ >= 900
  if (gridDim.y > 1U) {
    // [tile of the block][row t][output row r][gate, up], after `sums`.
    float* const mine = sums + (kAffineWarps * kTileRows * kCols);
    const std::uint32_t tile = warp / (split * kWays);
    const auto at = [&](std::uint32_t r, std::uint32_t t) {
      return ((((tile * a.rows) + t) * kTileRows) + r) * kWays;
    };
    if (lead) {
      for (std::uint32_t idx = lane; idx < kTileRows * a.rows; idx += 32U) {
        const std::uint32_t r = idx % kTileRows;
        const std::uint32_t t = idx / kTileRows;
        mine[at(r, t)] = row_sum(warp, r, t);
        if constexpr (kGlu) mine[at(r, t) + 1U] = row_sum(warp + split, r, t);
      }
    }
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();  // every block's sums are in
    if (lead && cluster.block_rank() == 0U) {
      for (std::uint32_t idx = lane; idx < kTileRows * a.rows; idx += 32U) {
        const std::uint32_t r = idx % kTileRows;
        const std::uint32_t t = idx / kTileRows;
        if (n0 + r >= a.outputs) continue;
        float gate = mine[at(r, t)];
        float up = kGlu ? mine[at(r, t) + 1U] : 0.0f;
        for (std::uint32_t b = 1; b < gridDim.y; ++b) {
          const float* other = cluster.map_shared_rank(mine, b);
          gate += other[at(r, t)];
          if constexpr (kGlu) up += other[at(r, t) + 1U];
        }
        write(r, t, gate, up);
      }
    }
    cluster.sync();  // block 0's reads are done; the others' shared memory may go
    return;
  }
#else
  if (gridDim.y > 1U) __trap();  // clusters are sm_90 on (AffineClusterOf)
#endif
  if (!lead) return;
  for (std::uint32_t idx = lane; idx < kTileRows * a.rows; idx += 32U) {
    const std::uint32_t r = idx % kTileRows;
    const std::uint32_t t = idx / kTileRows;
    if (n0 + r >= a.outputs) continue;
    write(r, t, row_sum(warp, r, t), kGlu ? row_sum(warp + split, r, t) : 0.0f);
  }
#else
  (void)a;
  (void)split;
  (void)xrows;
  (void)sub;
  __trap();  // the host never launches it below sm_80
#endif
}

// Persistent Stream-K variant of AffineVectorKernel (kMt == 1, split == 1) that
// eliminates wave-tail underutilization when the tile-group grid does not divide
// evenly into resident SM slots (e.g. 5-vs-3 dimensions on 48-SM GB10). Each of
// P persistent blocks processes a contiguous range of (tile_group, stage) units:
// complete tile-groups write directly to a.y; only boundary split tile-groups
// write unscaled per-warp partial sums to a.prepared and are reduced in exact
// ascending K-stage order by AffineStreamKReduceKernel.
template <class T, int kNt, int kP, bool kGlu, bool kOffset>
__global__ void __launch_bounds__(kAffineWarps * 32, 2)
    AffineStreamKKernel(const Args a, const std::uint32_t xrows, const std::uint32_t sub,
                        const std::uint32_t groups, const std::uint32_t stages_per_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kMt = 1;
  constexpr std::uint32_t kWays = kGlu ? 2U : 1U;
  constexpr std::uint32_t kParts = Element2<T>::kParts;
  constexpr int kStages = kAffineStages;
  constexpr int kRows = 2;
  constexpr std::uint32_t kTileRows = 16U;
  constexpr int kWpl = 4 / kP;
  constexpr std::uint32_t kGroupBytes = kAffineChunkBytes / kP;
  constexpr std::uint32_t kPitch = kAffinePitch;
  constexpr std::uint32_t kStageBytes = kTileRows * kPitch;
  constexpr std::uint32_t kCols = (8U * kNt) + 1U;
  constexpr std::uint32_t kXStage = kAffineStageChunks * kAffineChunk;
  constexpr bool kScaled = std::is_same_v<T, __half>;
  extern __shared__ __align__(16) std::uint8_t affine_shared[];

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;
  const std::uint32_t op = warp % kWays;
  const std::uint32_t chunks = a.w.k / kAffineChunk;
  const Operand p = op == 0U ? a.w : a.w2;
  const std::uint32_t first = op == 0U ? a.first : a.first2;
  const auto group_of = [&](std::uint32_t chunk, int sub_g) {
    return ((chunk * kAffineChunk) / p.group) + static_cast<std::uint32_t>(sub_g);
  };

  std::uint8_t* const staged = affine_shared + (warp * kStages * kStageBytes);
  const std::uint32_t copy_row = lane >> 4U;
  const std::uint32_t copy_byte = (lane & 15U) * 16U;
  float* const xs =
      reinterpret_cast<float*>(affine_shared + (kAffineWarps * kStages * kStageBytes));
  const std::uint32_t inputs = a.x2 != nullptr && a.x2 != a.x ? 2U : 1U;
  const std::uint32_t cols = a.rows * kParts;
  const std::uint32_t sub_words = sub * 16U;
  const std::uint32_t ring_parts = inputs * cols * sub_words;
  const std::uint32_t ring_sums = kOffset ? inputs * a.rows * 16U : 0U;
  uint4* const xsplit = reinterpret_cast<uint4*>(xs + (kStages * xrows * kXStage));
  float* const xsum = reinterpret_cast<float*>(xsplit + ring_parts);
  float* const xscale = xsum + ring_sums;
  const std::uint32_t self = kGlu && inputs == 2U ? op : 0U;
  const uint4* const bsplit = xsplit + (self * cols * sub_words);
  const float* const bsum = xsum + (self * a.rows * 16U);

  float* const partials = static_cast<float*>(a.prepared);
  const std::uint64_t partials_bytes =
      ((2U * static_cast<std::uint64_t>(kAffineMaxStreamKBlocks) * 64U * a.rows * 4U) + 255U) /
      256U * 256U;
  float* const scales_out =
      reinterpret_cast<float*>(static_cast<std::uint8_t*>(a.prepared) + partials_bytes);

#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  if constexpr (kScaled) {
    auto* const most = reinterpret_cast<std::uint32_t*>(xscale);
    if (threadIdx.x < inputs * a.rows) most[threadIdx.x] = 0U;
    __syncthreads();
    for (std::uint32_t it = 0; it < inputs * a.rows; ++it) {
      const std::uint32_t t = it % a.rows;
      AffineRowMost((it < a.rows ? a.x : a.x2) + (static_cast<std::uint64_t>(t) * a.x_stride),
                    a.w.k, most + it);
    }
    __syncthreads();
    if (threadIdx.x < inputs * a.rows) {
      const float sc = AffineScaleOfMost(most[threadIdx.x]);
      xscale[threadIdx.x] = sc;
      if (blockIdx.x == 0U) scales_out[threadIdx.x] = sc;
    }
    __syncthreads();
  }

  const std::uint8_t p_elem = p.scale_type & kAffineScaleElement;
  const bool p_has_zp = (p.scale_type & kAffineZeroPoint) != 0;
  const bool p_has_zp_buf = p_has_zp && p.biases != nullptr;
  const bool p_sym_zp = p_has_zp && p.biases == nullptr;
  const std::uint64_t p_zero_row = (((p.k / p.group) * 4U) + 7U) / 8U;
  const bool fast_g32_groups =
      (kP == 4) && !kOffset && (p_elem != 3U) &&
      ((reinterpret_cast<std::uintptr_t>(p.scales) & 7U) == 0U) &&
      ((p.scale_row_bytes & 7U) == 0U) &&
      (!p_has_zp_buf ||
       (((reinterpret_cast<std::uintptr_t>(p.biases) & 1U) == 0U) && ((p_zero_row & 1U) == 0U)));

  const std::uint32_t P = gridDim.x;
  const std::uint64_t total_stages = static_cast<std::uint64_t>(groups) * stages_per_group;
  const std::uint64_t s_begin = (static_cast<std::uint64_t>(blockIdx.x) * total_stages) / P;
  const std::uint64_t s_end = (static_cast<std::uint64_t>(blockIdx.x + 1U) * total_stages) / P;
  if (s_begin >= s_end) return;
  const std::uint32_t tg_first = static_cast<std::uint32_t>(s_begin / stages_per_group);
  const std::uint32_t tg_last = static_cast<std::uint32_t>((s_end - 1U) / stages_per_group);

  for (std::uint32_t tg = tg_first; tg <= tg_last; ++tg) {
    if (tg > tg_first) __syncthreads();
    const std::uint32_t st_begin =
        (tg == tg_first) ? static_cast<std::uint32_t>(s_begin % stages_per_group) : 0U;
    const std::uint32_t st_end =
        (tg == tg_last) ? static_cast<std::uint32_t>((s_end - 1U) % stages_per_group) + 1U
                        : stages_per_group;
    const std::uint32_t local_stages = st_end - st_begin;
    const std::uint32_t n0 = ((tg * (kAffineWarps / kWays)) + (warp / kWays)) * kTileRows;
    const std::uint32_t c_end = n0 < a.outputs ? min(st_end * kAffineStageChunks, chunks) : 0U;
    const std::uint32_t c_blk_end = min(st_end * kAffineStageChunks, chunks);
    std::uint32_t row[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r)
      row[r] = first + min(n0 + g + (8U * static_cast<std::uint32_t>(r)), a.outputs - 1U);

    const auto convert = [&](std::uint32_t ls, std::uint32_t u0) {
      const std::uint32_t st_abs = st_begin + ls;
      const std::uint32_t total = inputs * a.rows * sub_words;
      for (std::uint32_t base = 0; base + (warp * 32U) < total; base += kAffineWarps * 32U) {
        const std::uint32_t item = base + threadIdx.x;
        const bool live = item < total;
        const std::uint32_t wl = item % sub_words;
        const std::uint32_t rest = item / sub_words;
        const std::uint32_t t = rest % a.rows;
        const std::uint32_t in = rest / a.rows;
        const std::uint32_t uu = u0 + (wl / 16U);
        const std::uint32_t wq = wl % 16U;
        const std::uint32_t cc = (st_abs * kAffineStageChunks) + uu;
        const bool valid = live && cc < c_blk_end;
        float v[8] = {};
        if (valid) {
          float4 v0;
          float4 v1;
          if (in == 0U && t < xrows) {
            const auto* xp = reinterpret_cast<const float4*>(
                xs + ((((ls % kStages) * xrows) + t) * kXStage) + (uu * kAffineChunk) + (8U * wq));
            v0 = xp[0];
            v1 = xp[1];
          } else {
            const auto* xp = reinterpret_cast<const float4*>(
                (in == 0U ? a.x : a.x2) + (static_cast<std::uint64_t>(t) * a.x_stride) +
                (cc * kAffineChunk) + (8U * wq));
            v0 = xp[0];
            v1 = xp[1];
          }
          v[0] = v0.x;
          v[1] = v0.y;
          v[2] = v0.z;
          v[3] = v0.w;
          v[4] = v1.x;
          v[5] = v1.y;
          v[6] = v1.z;
          v[7] = v1.w;
          if constexpr (kScaled) {
            const float scale = xscale[(in * a.rows) + t];
#pragma unroll
            for (int l = 0; l < 8; ++l) v[l] *= scale;
          }
        }
        constexpr std::uint32_t kGroupWords = 16U / kP;
        const std::uint32_t gs = wq / kGroupWords;
        const std::uint32_t rem = wq % kGroupWords;
        const std::uint32_t slot =
            (((((uu - u0) * 4U) + (gs * kWpl) + (rem % kWpl)) * 4U) + (rem / kWpl));
        uint4* const to = xsplit + (in * cols * sub_words);
#pragma unroll
        for (std::uint32_t e = 0; e < kParts; ++e) {
          std::uint32_t out[4];
          InputPart<T>(v, e, out);
          const std::uint32_t col = (t * kParts) + e;
          if (valid)
            to[(col * sub_words) + (slot ^ ((col & 1U) * 4U))] =
                make_uint4(out[0], out[1], out[2], out[3]);
        }
        if constexpr (kOffset) {
          float sum = v[0];
#pragma unroll
          for (int e = 1; e < 8; ++e) sum += v[e];
#pragma unroll
          for (std::uint32_t o = 1; o < kGroupWords; o *= 2U)
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, static_cast<int>(o));
          if (valid && rem == 0U) xsum[(((in * a.rows) + t) * 16U) + (uu * kP) + gs] = sum;
        }
      }
    };

    const auto issue = [&](std::uint32_t ls) {
      if (ls < local_stages) {
        const std::uint32_t c0 = (st_begin + ls) * kAffineStageChunks;
        const std::uint32_t at = threadIdx.x * 4U;
        if (c0 + (at / kAffineChunk) < c_blk_end) {
          for (std::uint32_t t = 0; t < xrows; ++t)
            CpAsync16(
                xs + ((((ls % kStages) * xrows) + t) * kXStage) + at,
                a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (c0 * kAffineChunk) + at);
        }
        if (c0 + (copy_byte / kAffineChunkBytes) < c_end) {
          std::uint8_t* to = staged + ((ls % kStages) * kStageBytes);
          const std::uint8_t* from = p.data + (c0 * kAffineChunkBytes) + copy_byte;
#pragma unroll
          for (std::uint32_t i = 0; i < kTileRows / 2U; ++i) {
            const std::uint32_t lr = (2U * i) + copy_row;
            const std::uint32_t out = min(n0 + lr, a.outputs - 1U);
            CpAsync16(to + (lr * kPitch) + (copy_byte ^ AffineSwizzle<kP>(lr)),
                      from + ((first + out) * static_cast<std::uint64_t>(p.row_bytes)));
          }
        }
      }
      CpAsyncCommit();
    };

    const auto load_groups = [&](std::uint32_t ls, AffineGroupBits(&gb)[kRows][kP]) {
      const std::uint32_t cc = ((st_begin + ls) * kAffineStageChunks) + q;
      if (ls < local_stages && cc < c_end) {
        if constexpr (kP == 4 && !kOffset) {
          if (fast_g32_groups) {
            const std::uint32_t g0 = group_of(cc, 0);
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              const std::uint64_t at =
                  (row[r] * static_cast<std::uint64_t>(p.scale_row_bytes)) + (g0 * 2U);
              const uint2 sc = __ldg(reinterpret_cast<const uint2*>(p.scales + at));
              gb[r][0].scale = sc.x;
              gb[r][1].scale = sc.y;
              gb[r][0].extra =
                  p_has_zp_buf
                      ? static_cast<std::uint32_t>(__ldg(reinterpret_cast<const std::uint16_t*>(
                            p.biases + (row[r] * p_zero_row) + (g0 / 2U))))
                      : 0U;
            }
            return;
          }
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r)
#pragma unroll
          for (int s = 0; s < kP; ++s) gb[r][s] = AffineGroupLoad(p, row[r], group_of(cc, s));
      }
    };

    float acc[kMt][kNt][4];
#pragma unroll
    for (int j = 0; j < kNt; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[0][j][e] = 0.0f;

    const auto sum_chunk = [&](std::uint32_t cc, const std::uint8_t* at, std::uint32_t u,
                               const AffineGroupBits(&gb)[kRows][kP]) {
      std::uint32_t w[kRows][4];
#pragma unroll
      for (int r = 0; r < kRows; ++r)
#pragma unroll
        for (int s = 0; s < kP; ++s) {
          const std::uint32_t lr = g + (8U * static_cast<std::uint32_t>(r));
          LoadSharedWords<kWpl>(at + (lr * kPitch) +
                                    ((u * kAffineChunkBytes + (s * kGroupBytes) + (q * kWpl * 4U)) ^
                                     AffineSwizzle<kP>(lr)),
                                &w[r][s * kWpl]);
        }
      std::uint32_t packed_sc[kRows][2];
      std::uint32_t packed_zp[kRows];
      if constexpr (kP == 4 && !kOffset) {
        if (fast_g32_groups) {
          const auto from = static_cast<int>((g << 2U) | u);
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            packed_sc[r][0] = __shfl_sync(0xFFFFFFFFU, gb[r][0].scale, from);
            packed_sc[r][1] = __shfl_sync(0xFFFFFFFFU, gb[r][1].scale, from);
            packed_zp[r] = p_has_zp_buf ? __shfl_sync(0xFFFFFFFFU, gb[r][0].extra, from)
                                        : (p_sym_zp ? 0x8888U : 0U);
          }
        }
      }
#pragma unroll
      for (int s = 0; s < kP; ++s) {
        if constexpr (kP == 4 && !kOffset) {
          if (fast_g32_groups && p_elem == 2U && p_has_zp) {
            const std::uint32_t sb0 =
                (s & 1) != 0 ? (packed_sc[0][s >> 1] >> 16U) : (packed_sc[0][s >> 1] & 0xFFFFU);
            const std::uint32_t sb1 =
                (s & 1) != 0 ? (packed_sc[1][s >> 1] >> 16U) : (packed_sc[1][s >> 1] & 0xFFFFU);
            if (__all_sync(0xFFFFFFFFU,
                           (p_sym_zp || (packed_zp[0] == 0x8888U && packed_zp[1] == 0x8888U)) &&
                               Bf16ScaleExactInF16(sb0) && Bf16ScaleExactInF16(sb1))) {
              const __half sh0 = __float2half_rn(__uint_as_float(sb0 << 16U));
              const __half sh1 = __float2half_rn(__uint_as_float(sb1 << 16U));
              const __half2 sc2_0(sh0, sh0);
              const __half2 sc2_1(sh1, sh1);
              constexpr std::uint32_t kCtr8 = Element2<T>::kMagic | 8U | (8U << 16U);
              std::uint32_t xb[kNt][4];
              const std::uint32_t slot =
                  (((((u % sub) * 4U) + static_cast<std::uint32_t>(s)) * 4U) + q);
#pragma unroll
              for (int j = 0; j < kNt; ++j) {
                const std::uint32_t col = (8U * static_cast<std::uint32_t>(j)) + g;
                uint4 b = make_uint4(0U, 0U, 0U, 0U);
                if (col < cols) b = bsplit[(col * sub_words) + (slot ^ ((col & 1U) * 4U))];
                xb[j][0] = b.x;
                xb[j][1] = b.y;
                xb[j][2] = b.z;
                xb[j][3] = b.w;
              }
#pragma unroll
              for (int step = 0; step < 2; ++step) {
                const int j0 = 2 * step;
                const std::uint32_t af[4] = {CodePairScaledF16(w[0][s], j0, kCtr8, sc2_0),
                                             CodePairScaledF16(w[1][s], j0, kCtr8, sc2_1),
                                             CodePairScaledF16(w[0][s], j0 + 1, kCtr8, sc2_0),
                                             CodePairScaledF16(w[1][s], j0 + 1, kCtr8, sc2_1)};
#pragma unroll
                for (int j = 0; j < kNt; ++j) AffineMma<T>(acc[0][j], af, xb[j][j0], xb[j][j0 + 1]);
              }
              continue;
            }
          }
        }
        AffineGroupValues gv[kRows];
        if constexpr (kP == 4 && !kOffset) {
          if (fast_g32_groups) {
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              const std::uint32_t sc_word = packed_sc[r][s >> 1];
              const std::uint32_t sc_bits = (s & 1) != 0 ? (sc_word >> 16U) : (sc_word & 0xFFFFU);
              gv[r].s = (p_elem == 2U)
                            ? __uint_as_float(sc_bits << 16U)
                            : __half2float(__ushort_as_half(static_cast<unsigned short>(sc_bits)));
              const std::uint32_t centre_int = p_has_zp ? ((packed_zp[r] >> (4U * s)) & 15U) : 0U;
              gv[r].centre = Element2<T>::kMagic | centre_int | (centre_int << 16U);
            }
          } else {
            const auto from = static_cast<int>((g << 2U) | u);
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              AffineGroupBits bits;
              bits.scale = __shfl_sync(0xFFFFFFFFU, gb[r][s].scale, from);
              bits.extra = __shfl_sync(0xFFFFFFFFU, gb[r][s].extra, from);
              gv[r] = AffineGroupOf<T>(p, bits, group_of(cc, s));
            }
          }
        } else {
          const auto from = static_cast<int>((g << 2U) | u);
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            AffineGroupBits bits;
            bits.scale = __shfl_sync(0xFFFFFFFFU, gb[r][s].scale, from);
            bits.extra = __shfl_sync(0xFFFFFFFFU, gb[r][s].extra, from);
            gv[r] = AffineGroupOf<T>(p, bits, group_of(cc, s));
          }
        }
        float part[kNt][4];
#pragma unroll
        for (int j = 0; j < kNt; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) part[j][e] = 0.0f;
#pragma unroll
        for (int l = 0; l < kWpl; ++l) {
          const int i = (s * kWpl) + l;
          std::uint32_t xb[kNt][4];
          const std::uint32_t slot =
              (((((u % sub) * 4U) + static_cast<std::uint32_t>(i)) * 4U) + q);
#pragma unroll
          for (int j = 0; j < kNt; ++j) {
            const std::uint32_t col = (8U * static_cast<std::uint32_t>(j)) + g;
            uint4 b = make_uint4(0U, 0U, 0U, 0U);
            if (col < cols) b = bsplit[(col * sub_words) + (slot ^ ((col & 1U) * 4U))];
            xb[j][0] = b.x;
            xb[j][1] = b.y;
            xb[j][2] = b.z;
            xb[j][3] = b.w;
          }
#pragma unroll
          for (int step = 0; step < 2; ++step) {
            const int j0 = 2 * step;
            const std::uint32_t af[4] = {CodePair<T>(w[0][i], j0, gv[0].centre),
                                         CodePair<T>(w[1][i], j0, gv[1].centre),
                                         CodePair<T>(w[0][i], j0 + 1, gv[0].centre),
                                         CodePair<T>(w[1][i], j0 + 1, gv[1].centre)};
#pragma unroll
            for (int j = 0; j < kNt; ++j) AffineMma<T>(part[j], af, xb[j][j0], xb[j][j0 + 1]);
          }
        }
        float s0[kNt];
        float s1[kNt];
        if constexpr (kOffset) {
#pragma unroll
          for (int j = 0; j < kNt; ++j) {
            const std::uint32_t c0 = (8U * static_cast<std::uint32_t>(j)) + (2U * q);
            const std::uint32_t at0 =
                ((c0 / kParts) * 16U) + (u * kP) + static_cast<std::uint32_t>(s);
            const std::uint32_t at1 =
                (((c0 + 1U) / kParts) * 16U) + (u * kP) + static_cast<std::uint32_t>(s);
            s0[j] = c0 < cols ? bsum[at0] : 0.0f;
            s1[j] = c0 + 1U < cols ? bsum[at1] : 0.0f;
          }
        }
#pragma unroll
        for (int j = 0; j < kNt; ++j) {
          float* y = acc[0][j];
          const float* pp = part[j];
          y[0] = fmaf(gv[0].s, pp[0], y[0]);
          y[1] = fmaf(gv[0].s, pp[1], y[1]);
          y[2] = fmaf(gv[1].s, pp[2], y[2]);
          y[3] = fmaf(gv[1].s, pp[3], y[3]);
          if constexpr (kOffset) {
            const std::uint32_t c0 = (8U * static_cast<std::uint32_t>(j)) + (2U * q);
            if (c0 % kParts == 0U) {
              y[0] = fmaf(gv[0].o, s0[j], y[0]);
              y[2] = fmaf(gv[1].o, s0[j], y[2]);
            }
            if ((c0 + 1U) % kParts == 0U) {
              y[1] = fmaf(gv[0].o, s1[j], y[1]);
              y[3] = fmaf(gv[1].o, s1[j], y[3]);
            }
          }
        }
      }
    };

    AffineGroupBits gq[kStages][kRows][kP] = {};
#pragma unroll
    for (int st = 0; st + 1 < kStages; ++st) {
      issue(static_cast<std::uint32_t>(st));
      load_groups(static_cast<std::uint32_t>(st), gq[st]);
    }
    for (std::uint32_t ls = 0; ls < local_stages; ls += kStages) {
#pragma unroll
      for (int k = 0; k < kStages; ++k) {
        const std::uint32_t sk = ls + static_cast<std::uint32_t>(k);
        if (sk >= local_stages) break;
        CpAsyncWait<kStages - 2>();
        __syncthreads();
        issue(sk + kStages - 1U);
        load_groups(sk + kStages - 1U, gq[(k + kStages - 1) % kStages]);
        const std::uint8_t* at = staged + (static_cast<std::uint32_t>(k) * kStageBytes);
        const std::uint32_t c0 = (st_begin + sk) * kAffineStageChunks;
#pragma unroll 1
        for (std::uint32_t u = 0; u < kAffineStageChunks; ++u) {
          if (u % sub == 0U) {
            if (u != 0U) __syncthreads();
            convert(sk, u);
            __syncthreads();
          }
          if (c0 + u < c_end) sum_chunk(c0 + u, at, u, gq[k]);
        }
      }
    }
    CpAsyncWait<0>();

    float* const sums = reinterpret_cast<float*>(affine_shared);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kNt; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const std::uint32_t r = g + (e >= 2 ? 8U : 0U);
        const std::uint32_t col =
            (8U * static_cast<std::uint32_t>(j)) + (2U * q) + static_cast<std::uint32_t>(e & 1);
        sums[(((warp * kTileRows) + r) * kCols) + col] = acc[0][j][e];
      }
    __syncthreads();

    const auto row_sum = [&](std::uint32_t w0, std::uint32_t r, std::uint32_t t) {
      float y = sums[(((w0 * kTileRows) + r) * kCols) + (t * kParts)];
#pragma unroll
      for (std::uint32_t e = 1; e < kParts; ++e)
        y += sums[(((w0 * kTileRows) + r) * kCols) + (t * kParts) + e];
      return y;
    };

    const bool is_full = (st_begin == 0U && st_end == stages_per_group);
    if (is_full) {
      if (op == 0U && n0 < a.outputs) {
        for (std::uint32_t idx = lane; idx < kTileRows * a.rows; idx += 32U) {
          const std::uint32_t r = idx % kTileRows;
          const std::uint32_t t = idx / kTileRows;
          const std::uint32_t n = n0 + r;
          if (n >= a.outputs) continue;
          float gate = row_sum(warp, r, t);
          if constexpr (kScaled) gate *= InversePow2(xscale[t]);
          float* out = a.y + (static_cast<std::uint64_t>(t) * a.y_stride) + n;
          if constexpr (kGlu) {
            float up = row_sum(warp + 1U, r, t);
            if constexpr (kScaled) up *= InversePow2(xscale[((inputs - 1U) * a.rows) + t]);
            *out = Glu(a.glu, gate * RowScale(a.w, a.first + n), up * RowScale(a.w2, a.first2 + n),
                       a.limit);
          } else {
            *out = gate * RowScale(a.w, a.first + n);
          }
        }
      }
    } else {
      const std::uint32_t slot = (tg == tg_first) ? (2U * blockIdx.x) : ((2U * blockIdx.x) + 1U);
      float* const dst = partials + (static_cast<std::uint64_t>(slot) * 64U * a.rows);
      for (std::uint32_t idx = lane; idx < kTileRows * a.rows; idx += 32U) {
        const std::uint32_t r = idx % kTileRows;
        const std::uint32_t t = idx / kTileRows;
        dst[(((t * kAffineWarps) + warp) * kTileRows) + r] = row_sum(warp, r, t);
      }
    }
  }
#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
#else
  (void)a;
  (void)xrows;
  (void)sub;
  (void)groups;
  (void)stages_per_group;
  __trap();
#endif
}

template <class T, bool kGlu>
__global__ void __launch_bounds__(kAffineWarps * 32)
    AffineStreamKReduceKernel(const Args a, const std::uint32_t groups,
                              const std::uint32_t stages_per_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kWays = kGlu ? 2U : 1U;
  constexpr std::uint32_t kTileRows = 16U;
  constexpr bool kScaled = std::is_same_v<T, __half>;
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const std::uint32_t P = gridDim.x;
  const std::uint32_t b = blockIdx.x;
  const std::uint64_t total_stages = static_cast<std::uint64_t>(groups) * stages_per_group;
  const auto s_begin_of = [&](std::uint32_t blk) {
    return (static_cast<std::uint64_t>(blk) * total_stages) / P;
  };
  const auto s_end_of = [&](std::uint32_t blk) {
    return (static_cast<std::uint64_t>(blk + 1U) * total_stages) / P;
  };
  const auto b_of_stage = [&](std::uint64_t x) {
    return static_cast<std::uint32_t>((((x + 1U) * P) - 1U) / total_stages);
  };
  const std::uint32_t tg = static_cast<std::uint32_t>((s_end_of(b) - 1U) / stages_per_group);
  const std::uint32_t b_first = b_of_stage(static_cast<std::uint64_t>(tg) * stages_per_group);
  const std::uint32_t b_last =
      b_of_stage((static_cast<std::uint64_t>(tg + 1U) * stages_per_group) - 1U);
  if (b != b_first || b_first == b_last) return;

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t op = warp % kWays;
  if (op != 0U) return;
  const std::uint32_t n0 = ((tg * (kAffineWarps / kWays)) + (warp / kWays)) * kTileRows;
  if (n0 >= a.outputs) return;

  const std::uint32_t inputs = a.x2 != nullptr && a.x2 != a.x ? 2U : 1U;
  const float* const partials = static_cast<const float*>(a.prepared);
  const std::uint64_t partials_bytes =
      ((2U * static_cast<std::uint64_t>(kAffineMaxStreamKBlocks) * 64U * a.rows * 4U) + 255U) /
      256U * 256U;
  const float* const scales_in =
      reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(a.prepared) + partials_bytes);

  for (std::uint32_t idx = lane; idx < kTileRows * a.rows; idx += 32U) {
    const std::uint32_t r = idx % kTileRows;
    const std::uint32_t t = idx / kTileRows;
    const std::uint32_t n = n0 + r;
    if (n >= a.outputs) continue;
    float gate = 0.0f;
    float up = 0.0f;
    for (std::uint32_t k = b_first; k <= b_last; ++k) {
      const std::uint32_t k_tg_first = static_cast<std::uint32_t>(s_begin_of(k) / stages_per_group);
      const std::uint32_t slot = (tg == k_tg_first) ? (2U * k) : ((2U * k) + 1U);
      const float* const src = partials + (static_cast<std::uint64_t>(slot) * 64U * a.rows);
      gate += src[(((t * kAffineWarps) + warp) * kTileRows) + r];
      if constexpr (kGlu) up += src[(((t * kAffineWarps) + (warp + 1U)) * kTileRows) + r];
    }
    if constexpr (kScaled) gate *= InversePow2(scales_in[t]);
    float* out = a.y + (static_cast<std::uint64_t>(t) * a.y_stride) + n;
    if constexpr (kGlu) {
      if constexpr (kScaled) up *= InversePow2(scales_in[((inputs - 1U) * a.rows) + t]);
      *out =
          Glu(a.glu, gate * RowScale(a.w, a.first + n), up * RowScale(a.w2, a.first2 + n), a.limit);
    } else {
      *out = gate * RowScale(a.w, a.first + n);
    }
  }
#else
  (void)a;
  (void)groups;
  (void)stages_per_group;
  __trap();
#endif
}

// Direct register-only 4-bit group_size=32 vector kernel (zero shared memory,
// zero __syncthreads(), 32-lane warps x 16-byte coalesced uint4 code loads =
// 1 exact group of 32 per lane, 2-stage software-pipelined across K).
template <int Cols, int Outs, bool kGlu>
__global__ void __launch_bounds__(128) Affine4G32DirectKernel(const Args a) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warps = blockDim.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * warps) + (threadIdx.x >> 5U)) * Outs;
  if (n0 >= a.outputs) return;

  const std::uint32_t groups = a.w.k >> 5U;
  const std::uint8_t scale_elem = a.w.scale_type & kAffineScaleElement;
  const bool has_zp = (a.w.scale_type & kAffineZeroPoint) != 0;
  const std::uint64_t zero_row = ((static_cast<std::uint64_t>(groups) * 4U) + 7U) / 8U;

  std::uint32_t r0[Outs];
  std::uint32_t r1[kGlu ? Outs : 1];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t idx = min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    r0[o] = a.first + idx;
    if constexpr (kGlu) r1[o] = a.first2 + idx;
  }

  float acc0[Outs][Cols];
  float acc1[kGlu ? Outs : 1][kGlu ? Cols : 1];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      acc0[o][t] = 0.0f;
      if constexpr (kGlu) acc1[o][t] = 0.0f;
    }
  }

  constexpr std::uint32_t kMagic = Element2<__half>::kMagic;
  const auto load_meta = [&](const Operand& op, std::uint32_t row, std::uint32_t g, float& sc,
                             __half2& ctr) {
    const std::uint64_t srow =
        static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(op.scale_row_bytes);
    if (scale_elem == 2U) {
      const auto u = __ldg(reinterpret_cast<const unsigned short*>(op.scales + srow + (g * 2U)));
      sc = __uint_as_float(static_cast<std::uint32_t>(u) << 16U);
    } else if (scale_elem == 3U) {
      sc = __ldg(reinterpret_cast<const float*>(op.scales + srow + (g * 4U)));
    } else {
      const auto u = __ldg(reinterpret_cast<const unsigned short*>(op.scales + srow + (g * 2U)));
      sc = __half2float(__ushort_as_half(u));
    }
    std::uint32_t z = 0U;
    if (has_zp) {
      if (op.biases == nullptr) {
        z = 8U;
      } else {
        const std::uint32_t zb =
            __ldg(op.biases + (static_cast<std::uint64_t>(row) * zero_row) + (g >> 1U));
        z = (g & 1U) != 0 ? ((zb >> 4U) & 15U) : (zb & 15U);
      }
    }
    const std::uint32_t cb = kMagic | z | (z << 16U);
    memcpy(&ctr, &cb, 4);
  };

  for (std::uint32_t g = lane; g < groups; g += 32U) {
    uint4 raw0[Outs];
    float sc0[Outs];
    __half2 ctr0[Outs];
    float grp0[Outs][Cols];
    uint4 raw1[kGlu ? Outs : 1];
    float sc1[kGlu ? Outs : 1];
    __half2 ctr1[kGlu ? Outs : 1];
    float grp1[kGlu ? Outs : 1][kGlu ? Cols : 1];
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      raw0[o] = __ldg(reinterpret_cast<const uint4*>(
          a.w.data + (static_cast<std::uint64_t>(r0[o]) * a.w.row_bytes) + (g * 16U)));
      load_meta(a.w, r0[o], g, sc0[o], ctr0[o]);
#pragma unroll
      for (int t = 0; t < Cols; ++t) grp0[o][t] = 0.0f;
      if constexpr (kGlu) {
        raw1[o] = __ldg(reinterpret_cast<const uint4*>(
            a.w2.data + (static_cast<std::uint64_t>(r1[o]) * a.w2.row_bytes) + (g * 16U)));
        load_meta(a.w2, r1[o], g, sc1[o], ctr1[o]);
#pragma unroll
        for (int t = 0; t < Cols; ++t) grp1[o][t] = 0.0f;
      }
    }
    const std::uint32_t k0 = g * 32U;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      float4 xv[Cols];
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          xv[t] = __ldg(reinterpret_cast<const float4*>(
                            a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + k0) +
                        q);
        }
      }
      const auto fma_row = [&](const uint4& raw, __half2 ctr, float (&grp)[Cols]) {
        const std::uint32_t word = (q < 2) ? raw.x : (q < 4 ? raw.y : (q < 6 ? raw.z : raw.w));
        const std::uint32_t w16 = (word >> ((q & 1) * 16)) & 0xFFFFU;
        const std::uint32_t m0 = (w16 & 0xFU) | (((w16 >> 4U) & 0xFU) << 16U) | kMagic;
        const std::uint32_t m1 = ((w16 >> 8U) & 0xFU) | (((w16 >> 12U) & 0xFU) << 16U) | kMagic;
        __half2 h0, h1;
        memcpy(&h0, &m0, 4);
        memcpy(&h1, &m1, 4);
        const float2 f0 = __half22float2(__hsub2(h0, ctr));
        const float2 f1 = __half22float2(__hsub2(h1, ctr));
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            float s = grp[t];
            s = fmaf(f0.x, xv[t].x, s);
            s = fmaf(f0.y, xv[t].y, s);
            s = fmaf(f1.x, xv[t].z, s);
            s = fmaf(f1.y, xv[t].w, s);
            grp[t] = s;
          }
        }
      };
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        fma_row(raw0[o], ctr0[o], grp0[o]);
        if constexpr (kGlu) fma_row(raw1[o], ctr1[o], grp1[o]);
      }
    }
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          acc0[o][t] = fmaf(sc0[o], grp0[o][t], acc0[o][t]);
          if constexpr (kGlu) acc1[o][t] = fmaf(sc1[o], grp1[o][t], acc1[o][t]);
        }
      }
    }
  }

#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float rs0 = RowScale(a.w, r0[o]);
    const float rs1 = kGlu ? RowScale(a.w2, r1[o]) : 1.0f;
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float g_sum = WarpSum(acc0[o][t]);
        const float u_sum = kGlu ? WarpSum(acc1[o][t]) : 0.0f;
        if (lane == 0U && n < a.outputs) {
          float* out = a.y + (static_cast<std::uint64_t>(t) * a.y_stride) + n;
          if constexpr (kGlu) {
            *out = Glu(a.glu, g_sum * rs0, u_sum * rs1, a.limit);
          } else {
            *out = g_sum * rs0;
          }
        }
      }
    }
  }
}

template <int Cols, int Outs>
__global__ void __launch_bounds__(128) Affine4G32SplitKKernel(const Args a) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t n0 = blockIdx.x * Outs;
  if (n0 >= a.outputs) return;

  const std::uint32_t groups = a.w.k >> 5U;
  const std::uint8_t scale_elem = a.w.scale_type & kAffineScaleElement;
  const bool has_zp = (a.w.scale_type & kAffineZeroPoint) != 0;
  const std::uint64_t zero_row = ((static_cast<std::uint64_t>(groups) * 4U) + 7U) / 8U;

  std::uint32_t r0[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    r0[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
  }

  float acc[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
  }

  constexpr std::uint32_t kMagic = Element2<__half>::kMagic;
  for (std::uint32_t g = threadIdx.x; g < groups; g += 128U) {
    uint4 raw[Outs];
    float sc[Outs];
    __half2 ctr[Outs];
    float grp[Outs][Cols];
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      raw[o] = __ldg(reinterpret_cast<const uint4*>(
          a.w.data + (static_cast<std::uint64_t>(r0[o]) * a.w.row_bytes) + (g * 16U)));
      const std::uint64_t srow =
          static_cast<std::uint64_t>(r0[o]) * static_cast<std::uint64_t>(a.w.scale_row_bytes);
      if (scale_elem == 2U) {
        const auto u = __ldg(reinterpret_cast<const unsigned short*>(a.w.scales + srow + (g * 2U)));
        sc[o] = __uint_as_float(static_cast<std::uint32_t>(u) << 16U);
      } else if (scale_elem == 3U) {
        sc[o] = __ldg(reinterpret_cast<const float*>(a.w.scales + srow + (g * 4U)));
      } else {
        const auto u = __ldg(reinterpret_cast<const unsigned short*>(a.w.scales + srow + (g * 2U)));
        sc[o] = __half2float(__ushort_as_half(u));
      }
      std::uint32_t z = 0U;
      if (has_zp) {
        if (a.w.biases == nullptr) {
          z = 8U;
        } else {
          const std::uint32_t zb =
              __ldg(a.w.biases + (static_cast<std::uint64_t>(r0[o]) * zero_row) + (g >> 1U));
          z = (g & 1U) != 0 ? ((zb >> 4U) & 15U) : (zb & 15U);
        }
      }
      const std::uint32_t cb = kMagic | z | (z << 16U);
      memcpy(&ctr[o], &cb, 4);
#pragma unroll
      for (int t = 0; t < Cols; ++t) grp[o][t] = 0.0f;
    }
    const std::uint32_t k0 = g * 32U;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      float4 xv[Cols];
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          xv[t] = __ldg(reinterpret_cast<const float4*>(
                            a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + k0) +
                        q);
        }
      }
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint32_t word =
            (q < 2) ? raw[o].x : (q < 4 ? raw[o].y : (q < 6 ? raw[o].z : raw[o].w));
        const std::uint32_t w16 = (word >> ((q & 1) * 16)) & 0xFFFFU;
        const std::uint32_t m0 = (w16 & 0xFU) | (((w16 >> 4U) & 0xFU) << 16U) | kMagic;
        const std::uint32_t m1 = ((w16 >> 8U) & 0xFU) | (((w16 >> 12U) & 0xFU) << 16U) | kMagic;
        __half2 h0, h1;
        memcpy(&h0, &m0, 4);
        memcpy(&h1, &m1, 4);
        const float2 f0 = __half22float2(__hsub2(h0, ctr[o]));
        const float2 f1 = __half22float2(__hsub2(h1, ctr[o]));
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            float s = grp[o][t];
            s = fmaf(f0.x, xv[t].x, s);
            s = fmaf(f0.y, xv[t].y, s);
            s = fmaf(f1.x, xv[t].z, s);
            s = fmaf(f1.y, xv[t].w, s);
            grp[o][t] = s;
          }
        }
      }
    }
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) acc[o][t] = fmaf(sc[o], grp[o][t], acc[o][t]);
      }
    }
  }

  __shared__ float smem[4][Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s = WarpSum(acc[o][t]);
        if (lane == 0U) smem[warp][o][t] = s;
      }
    }
  }
  __syncthreads();
  if (warp == 0U && lane < static_cast<std::uint32_t>(Outs * Cols)) {
    const std::uint32_t o = lane / static_cast<std::uint32_t>(Cols);
    const std::uint32_t t = lane % static_cast<std::uint32_t>(Cols);
    const std::uint32_t n = n0 + o;
    if (t < a.rows && n < a.outputs) {
      const float sum = smem[0][o][t] + smem[1][o][t] + smem[2][o][t] + smem[3][o][t];
      a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = sum * RowScale(a.w, r0[o]);
    }
  }
}

// 8-lane subwarp kernel for short K == 256 (8 groups of 32 = 1 uint4 per lane,
// zero loop overhead, all 32 lanes of every warp 100% utilized).
template <int Cols, int Outs>
__global__ void __launch_bounds__(128) Affine4G32ShortKKernel(const Args a) {
  const std::uint32_t g = threadIdx.x & 7U;
  const std::uint32_t subwarps = blockDim.x >> 3U;
  const std::uint32_t n0 = ((blockIdx.x * subwarps) + (threadIdx.x >> 3U)) * Outs;
  if (n0 >= a.outputs) return;

  const std::uint8_t scale_elem = a.w.scale_type & kAffineScaleElement;
  const bool has_zp = (a.w.scale_type & kAffineZeroPoint) != 0;
  constexpr std::uint64_t kZeroRow = 4U;  // (256 / 32) * 4 / 8
  constexpr std::uint32_t kMagic = Element2<__half>::kMagic;

  std::uint32_t r0[Outs];
  uint4 raw[Outs];
  float sc[Outs];
  __half2 ctr[Outs];
  float grp[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    r0[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    raw[o] = __ldg(reinterpret_cast<const uint4*>(
        a.w.data + (static_cast<std::uint64_t>(r0[o]) * a.w.row_bytes) + (g * 16U)));
    const std::uint64_t srow =
        static_cast<std::uint64_t>(r0[o]) * static_cast<std::uint64_t>(a.w.scale_row_bytes);
    if (scale_elem == 2U) {
      const auto u = __ldg(reinterpret_cast<const unsigned short*>(a.w.scales + srow + (g * 2U)));
      sc[o] = __uint_as_float(static_cast<std::uint32_t>(u) << 16U);
    } else if (scale_elem == 3U) {
      sc[o] = __ldg(reinterpret_cast<const float*>(a.w.scales + srow + (g * 4U)));
    } else {
      const auto u = __ldg(reinterpret_cast<const unsigned short*>(a.w.scales + srow + (g * 2U)));
      sc[o] = __half2float(__ushort_as_half(u));
    }
    std::uint32_t z = 0U;
    if (has_zp) {
      if (a.w.biases == nullptr) {
        z = 8U;
      } else {
        const std::uint32_t zb =
            __ldg(a.w.biases + (static_cast<std::uint64_t>(r0[o]) * kZeroRow) + (g >> 1U));
        z = (g & 1U) != 0 ? ((zb >> 4U) & 15U) : (zb & 15U);
      }
    }
    const std::uint32_t cb = kMagic | z | (z << 16U);
    memcpy(&ctr[o], &cb, 4);
#pragma unroll
    for (int t = 0; t < Cols; ++t) grp[o][t] = 0.0f;
  }

  const std::uint32_t k0 = g * 32U;
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    float4 xv[Cols];
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        xv[t] = __ldg(reinterpret_cast<const float4*>(
                          a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + k0) +
                      q);
      }
    }
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint32_t word =
          (q < 2) ? raw[o].x : (q < 4 ? raw[o].y : (q < 6 ? raw[o].z : raw[o].w));
      const std::uint32_t w16 = (word >> ((q & 1) * 16)) & 0xFFFFU;
      const std::uint32_t m0 = (w16 & 0xFU) | (((w16 >> 4U) & 0xFU) << 16U) | kMagic;
      const std::uint32_t m1 = ((w16 >> 8U) & 0xFU) | (((w16 >> 12U) & 0xFU) << 16U) | kMagic;
      __half2 h0, h1;
      memcpy(&h0, &m0, 4);
      memcpy(&h1, &m1, 4);
      const float2 f0 = __half22float2(__hsub2(h0, ctr[o]));
      const float2 f1 = __half22float2(__hsub2(h1, ctr[o]));
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          float s = grp[o][t];
          s = fmaf(f0.x, xv[t].x, s);
          s = fmaf(f0.y, xv[t].y, s);
          s = fmaf(f1.x, xv[t].z, s);
          s = fmaf(f1.y, xv[t].w, s);
          grp[o][t] = s;
        }
      }
    }
  }

#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float rs = RowScale(a.w, r0[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        float v = sc[o] * grp[o][t];
        v += __shfl_xor_sync(0xFFFFFFFFU, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
        if (g == 0U && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = v * rs;
        }
      }
    }
  }
}

template <int Cols, bool kGlu>
Status LaunchAffine4G32DirectCols(const Args& a, Stream stream) {
  auto* s = static_cast<cudaStream_t>(stream);
  if constexpr (kGlu) {
    Affine4G32DirectKernel<Cols, 2, true><<<Blocks(a.outputs, 8U), 128U, 0, s>>>(a);
    return Launched("llmp.decode.vector_glu");
  } else {
    if constexpr (Cols == 2) {
      if (a.outputs <= 256U) {
        Affine4G32SplitKKernel<2, 1><<<Blocks(a.outputs, 1U), 128U, 0, s>>>(a);
        return Launched("llmp.decode.vector");
      }
      if (a.outputs <= 4096U) {
        Affine4G32DirectKernel<2, 2, false><<<Blocks(a.outputs, 4U), 64U, 0, s>>>(a);
      } else {
        Affine4G32DirectKernel<2, 2, false><<<Blocks(a.outputs, 8U), 128U, 0, s>>>(a);
      }
    } else {
      if (a.outputs <= 512U) {
        Affine4G32DirectKernel<Cols, 2, false><<<Blocks(a.outputs, 4U), 64U, 0, s>>>(a);
      } else if (a.outputs <= 4096U) {
        Affine4G32DirectKernel<Cols, 4, false><<<Blocks(a.outputs, 8U), 64U, 0, s>>>(a);
      } else {
        Affine4G32DirectKernel<Cols, 4, false><<<Blocks(a.outputs, 16U), 128U, 0, s>>>(a);
      }
    }
    return Launched("llmp.decode.vector");
  }
}

// Persistent stream-K affine 4-bit vector kernel (128 threads = 4 warps,
// 2 CTAs per SM = 96 CTAs on GB10, 4 chunks/stage x 2 stages = 32 KiB codes +
// up to 16 KiB input ring = 48 KiB/CTA): keeps 256 B/row coalesced cp.async
// bursts and 2-CTA/SM barrier overlap while eliminating wave quantization.
// Deterministic: each split tile's partial sums are reduced in ascending CTA order.
inline constexpr int kPersistWarps = 4;
inline constexpr int kPersistBlocksPerSm = 2;
inline constexpr int kPersistStages = 2;
inline constexpr std::uint32_t kPersistStageChunks = 4;
inline constexpr std::uint32_t kPersistPitch = kPersistStageChunks * kAffineChunkBytes;  // 256 B
inline constexpr std::uint32_t kPersistStageBytes = 16U * kPersistPitch;                 // 4096 B
inline constexpr std::uint32_t kPersistCodesBytes =
    kPersistWarps * kPersistStages * kPersistStageBytes;  // 32768 B
inline constexpr std::uint32_t kPersistSumSlots = 16U;

template <class T, int kP, bool kGlu, bool kOffset>
__global__ void __launch_bounds__(kPersistWarps * 32, kPersistBlocksPerSm)
    AffinePersistentVectorKernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kWays = kGlu ? 2U : 1U;
  constexpr std::uint32_t kParts = Element2<T>::kParts;
  constexpr int kStages = kPersistStages;
  constexpr std::uint32_t kStageChunks = kPersistStageChunks;
  constexpr int kWpl = 4 / kP;
  constexpr std::uint32_t kGroupBytes = kAffineChunkBytes / kP;
  constexpr std::uint32_t kTileOut = (kPersistWarps / kWays) * 16U;  // 64 plain, 32 GLU
  constexpr bool kScaled = std::is_same_v<T, __half>;
  extern __shared__ __align__(16) std::uint8_t persist_shared[];

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;
  const std::uint32_t op = kGlu ? (warp & 1U) : 0U;
  const std::uint32_t tw = warp / kWays;  // 0..3 plain, 0..1 GLU
  const std::uint32_t chunks = a.w.k / kAffineChunk;
  const std::uint32_t k_steps = chunks / kStageChunks;
  const std::uint32_t n_tiles = (a.outputs + kTileOut - 1U) / kTileOut;
  const std::uint64_t total_iters = static_cast<std::uint64_t>(n_tiles) * k_steps;
  const std::uint32_t num_ctas = gridDim.x;
  const std::uint32_t b = blockIdx.x;
  const std::uint64_t iter_begin = (static_cast<std::uint64_t>(b) * total_iters) / num_ctas;
  const std::uint64_t iter_end = (static_cast<std::uint64_t>(b + 1U) * total_iters) / num_ctas;
  if (iter_begin >= iter_end) return;

  const Operand p = op == 0U ? a.w : a.w2;
  const std::uint32_t first = op == 0U ? a.first : a.first2;
  const std::uint32_t inputs = a.x2 != nullptr && a.x2 != a.x ? 2U : 1U;
  const std::uint32_t cols = a.rows * kParts;
  const std::uint32_t self = kGlu && inputs == 2U ? op : 0U;
  const std::uint32_t sub_words = kStageChunks * 16U;  // 64 uint4s per col per stage
  const std::uint32_t ring_parts = inputs * cols * sub_words;
  const std::uint32_t ring_sums = kOffset ? inputs * a.rows * kPersistSumSlots : 0U;

  std::uint8_t* const staged = persist_shared + (warp * kStages * kPersistStageBytes);
  uint4* const xsplit = reinterpret_cast<uint4*>(persist_shared + kPersistCodesBytes);
  float* const xsum = reinterpret_cast<float*>(xsplit + (kStages * ring_parts));
  float* const xscale = xsum + (kStages * ring_sums);
  const AffinePrepared prepared = AffinePreparedAt(a.prepared, a.w.k, a.rows, inputs);

  // 16 lanes copy a row's 256-byte run (2 rows/iter x 8 iters = 16 rows).
  const std::uint32_t copy_row = lane >> 4U;
  const std::uint32_t copy_byte = (lane & 15U) * 16U;

  const std::uint8_t scale_elem = p.scale_type & kAffineScaleElement;
  const bool pair16 =
      (kP >= 2) && (scale_elem != 3U) && ((p.scale_type & kAffineZeroPoint) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(p.scales) & 3U) == 0U) &&
      ((p.scale_row_bytes & 3U) == 0U) &&
      (p.biases == nullptr || ((reinterpret_cast<std::uintptr_t>(p.biases) & 3U) == 0U));
  const std::uint64_t zero_row =
      ((p.scale_type & kAffineZeroPoint) != 0U) ? ((((p.k / p.group) * 4U) + 7U) / 8U) : 0U;

#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  if constexpr (kScaled) {
    if (threadIdx.x < inputs * a.rows) xscale[threadIdx.x] = prepared.scales[threadIdx.x];
    __syncthreads();
  }

  // Schedule non-last split tile FIRST (publishes ws_ready[b] immediately without waiting),
  // then whole tiles, then last-CTA split tile LAST (eliminates cross-CTA spin-wait chains).
  // Single loop body avoids 3x inlining and keeps register count within 134-240 regs
  // (2 CTAs/SM via 128 threads x <=255 regs < 32K/CTA).
  const auto t_first = static_cast<std::uint32_t>(iter_begin / k_steps);
  const auto t_last = static_cast<std::uint32_t>((iter_end - 1U) / k_steps);
  const auto first_ks = static_cast<std::uint32_t>(iter_begin % k_steps);
  const auto last_ks = static_cast<std::uint32_t>(iter_end % k_steps);
  const bool has_non_last = (last_ks != 0U);
  const std::uint32_t whole_end = has_non_last ? t_last : (t_last + 1U);
  const bool has_last_cta = (first_ks != 0U);
  const std::uint32_t whole_begin = has_last_cta ? (t_first + 1U) : t_first;
  bool ran_any = false;

#pragma unroll 1
  for (int phase = 0; phase < 3; ++phase) {
    std::uint32_t t_beg = 0U;
    std::uint32_t t_end = 0U;
    std::uint32_t ks_begin = 0U;
    std::uint32_t ks_end = 0U;
    if (phase == 0) {
      if (!has_non_last) continue;
      t_beg = t_last;
      t_end = t_last + 1U;
      ks_begin = (t_last == t_first) ? first_ks : 0U;
      ks_end = last_ks;
    } else if (phase == 1) {
      if (has_non_last && t_last == t_first) break;
      t_beg = whole_begin;
      t_end = whole_end;
      ks_begin = 0U;
      ks_end = k_steps;
    } else {
      if (!has_last_cta || (has_non_last && t_last == t_first)) break;
      t_beg = t_first;
      t_end = t_first + 1U;
      ks_begin = first_ks;
      ks_end = k_steps;
    }
#pragma unroll 1
    for (std::uint32_t tile_n = t_beg; tile_n < t_end; ++tile_n) {
      if (ran_any) __syncthreads();
      ran_any = true;
      const std::uint32_t tile_stages = ks_end - ks_begin;
      const std::uint32_t tile_n0 = tile_n * kTileOut;
      const std::uint32_t n0 = tile_n0 + (tw * 16U);

      std::uint32_t row[2];
      row[0] = first + min(n0 + g, a.outputs - 1U);
      row[1] = first + min(n0 + g + 8U, a.outputs - 1U);

      const std::uint8_t* copy_src[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t lr = (2U * static_cast<std::uint32_t>(i)) + copy_row;
        const std::uint32_t out = min(n0 + lr, a.outputs - 1U);
        copy_src[i] =
            p.data + ((first + out) * static_cast<std::uint64_t>(p.row_bytes)) + copy_byte;
      }
      const std::uint8_t* scale_row_ptr[2];
      const std::uint8_t* bias_row_ptr[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const std::uint64_t off =
            static_cast<std::uint64_t>(row[r]) * static_cast<std::uint64_t>(p.scale_row_bytes);
        scale_row_ptr[r] = p.scales + off;
        bias_row_ptr[r] = p.biases != nullptr
                              ? (p.biases + ((p.scale_type & kAffineZeroPoint) != 0U
                                                 ? static_cast<std::uint64_t>(row[r]) * zero_row
                                                 : off))
                              : nullptr;
      }

      const auto group_of = [&](std::uint32_t chunk, int s) {
        if constexpr (kP == 1) {
          return p.group == kAffineChunk ? chunk : ((chunk * kAffineChunk) / p.group);
        }
        return ((chunk * kAffineChunk) / p.group) + static_cast<std::uint32_t>(s);
      };

      const auto issue = [&](std::uint32_t st, int slot) {
        const std::uint32_t ks = ks_begin + st;
        const std::uint32_t c0 = ks * kStageChunks;
        if (n0 < a.outputs) {
          std::uint8_t* const to = staged + (static_cast<std::uint32_t>(slot) * kPersistStageBytes);
          const std::uint64_t k_off = static_cast<std::uint64_t>(c0) * kAffineChunkBytes;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const std::uint32_t lr = (2U * static_cast<std::uint32_t>(i)) + copy_row;
            CpAsync16(to + (lr * kPersistPitch) + (copy_byte ^ AffineSwizzle<kP>(lr)),
                      copy_src[i] + k_off);
          }
#if __CUDA_ARCH__ >= 900
          if ((copy_byte & 127U) == 0U && st + 1U < tile_stages) {
            const std::uint64_t k_off_next =
                static_cast<std::uint64_t>(c0 + kStageChunks) * kAffineChunkBytes;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              asm volatile("prefetch.global.L2 [%0];" : : "l"(copy_src[i] + k_off_next));
            }
          }
#endif
        }
        uint4* const xto = xsplit + (static_cast<std::uint32_t>(slot) * ring_parts);
        const bool single_in = (inputs == 1U);
        for (std::uint32_t i = threadIdx.x; i < ring_parts; i += kPersistWarps * 32U) {
          const std::uint32_t j = i & 63U;
          const std::uint32_t col = single_in ? (i >> 6U) : ((i >> 6U) % cols);
          const std::uint32_t in = single_in ? 0U : ((i >> 6U) / cols);
          const std::uint32_t cc = c0 + (j >> 4U);
          CpAsync16Ca(xto + (i - j) + (j ^ ((col & 1U) * 4U)),
                      prepared.parts + (in * prepared.parts_per_input) +
                          (((static_cast<std::uint64_t>(col) * chunks) + cc) * 16U) + (j & 15U));
        }
        if constexpr (kOffset) {
          float* const sto = xsum + (static_cast<std::uint32_t>(slot) * ring_sums);
          for (std::uint32_t i = threadIdx.x; i < ring_sums; i += kPersistWarps * 32U) {
            const std::uint32_t j = i & 15U;
            if (j >= kStageChunks * kP) continue;
            const std::uint32_t t = single_in ? (i >> 4U) : ((i >> 4U) % a.rows);
            const std::uint32_t in = single_in ? 0U : ((i >> 4U) / a.rows);
            const std::uint32_t cc = c0 + (j / kP);
            CpAsync4(sto + i, prepared.sums + (((in * a.rows) + t) * prepared.sums_per_row) +
                                  (cc * kP) + (j % kP));
          }
        }
        CpAsyncCommit();
      };

      const bool p_has_zp = (p.scale_type & kAffineZeroPoint) != 0U;
      const bool p_has_zp_buf = p_has_zp && p.biases != nullptr;
      const bool fast_g128_group = (kP == 1) && (p.group == kAffineChunk);
      const std::uint32_t scale_stride = (scale_elem == 3U) ? 4U : 2U;
      const auto load_groups = [&](std::uint32_t st, AffineGroupBits(&gb)[2][kP]) {
        const std::uint32_t cc = ((ks_begin + st) * kStageChunks) + q;
        if (n0 < a.outputs) {
          if constexpr (kP == 1) {
            if (fast_g128_group) {
              const std::uint64_t s_off = static_cast<std::uint64_t>(cc) * scale_stride;
              const std::uint64_t z_off = static_cast<std::uint64_t>(cc >> 1U);
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                gb[r][0].scale = AffineScalarBits(scale_row_ptr[r] + s_off, scale_elem);
                if (p_has_zp_buf) {
                  gb[r][0].extra = __ldg(bias_row_ptr[r] + z_off);
                } else if (!p_has_zp && bias_row_ptr[r] != nullptr) {
                  gb[r][0].extra = AffineScalarBits(bias_row_ptr[r] + s_off, scale_elem);
                } else {
                  gb[r][0].extra = 0U;
                }
              }
              return;
            }
          }
          if (pair16) {
            const std::uint64_t g_off = static_cast<std::uint64_t>(group_of(cc, 0)) * 2U;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const std::uint8_t* const sp_base = scale_row_ptr[r] + g_off;
              const std::uint8_t* const bp_base =
                  bias_row_ptr[r] != nullptr ? (bias_row_ptr[r] + g_off) : nullptr;
#pragma unroll
              for (int s = 0; s < kP; s += 2) {
                const std::uint32_t sp =
                    __ldg(reinterpret_cast<const std::uint32_t*>(sp_base + (s * 2U)));
                gb[r][s].scale = sp & 0xFFFFU;
                gb[r][s + 1].scale = sp >> 16U;
                if (bp_base != nullptr) {
                  const std::uint32_t bp =
                      __ldg(reinterpret_cast<const std::uint32_t*>(bp_base + (s * 2U)));
                  gb[r][s].extra = bp & 0xFFFFU;
                  gb[r][s + 1].extra = bp >> 16U;
                } else {
                  gb[r][s].extra = 0U;
                  gb[r][s + 1].extra = 0U;
                }
              }
            }
          } else {
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
              for (int s = 0; s < kP; ++s) gb[r][s] = AffineGroupLoad(p, row[r], group_of(cc, s));
          }
        }
      };

      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      AffineGroupBits gq[kStages][2][kP] = {};

      // Prologue: prime kStages - 1 stages.
#pragma unroll
      for (int p_st = 0; p_st < kStages - 1; ++p_st) {
        if (static_cast<std::uint32_t>(p_st) < tile_stages) {
          issue(static_cast<std::uint32_t>(p_st), p_st);
          load_groups(static_cast<std::uint32_t>(p_st), gq[p_st]);
        } else {
          CpAsyncCommit();
        }
      }

      for (std::uint32_t st = 0; st < tile_stages; st += kStages) {
#pragma unroll
        for (int k = 0; k < kStages; ++k) {
          const std::uint32_t sk = st + static_cast<std::uint32_t>(k);
          if (sk >= tile_stages) break;
          CpAsyncWait<kStages - 2>();
          __syncthreads();
          const std::uint32_t nxt = sk + static_cast<std::uint32_t>(kStages - 1);
          const int nxt_slot = (k + kStages - 1) % kStages;
          if (nxt < tile_stages) {
            issue(nxt, nxt_slot);
            load_groups(nxt, gq[nxt_slot]);
          } else {
            CpAsyncCommit();
          }
          if (n0 < a.outputs) {
            const std::uint8_t* const at =
                staged + (static_cast<std::uint32_t>(k) * kPersistStageBytes);
            const uint4* const bsplit =
                xsplit + (static_cast<std::uint32_t>(k) * ring_parts) + (self * cols * sub_words);
            const float* const bsum = xsum + (static_cast<std::uint32_t>(k) * ring_sums) +
                                      (self * a.rows * kPersistSumSlots);
            const std::uint32_t c0 = (ks_begin + sk) * kStageChunks;
#pragma unroll 1
            for (std::uint32_t u = 0; u < kStageChunks; ++u) {
              std::uint32_t w[2][4];
#pragma unroll
              for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int s = 0; s < kP; ++s) {
                  const std::uint32_t lr = g + (8U * static_cast<std::uint32_t>(r));
                  LoadSharedWords<kWpl>(
                      at + (lr * kPersistPitch) +
                          ((u * kAffineChunkBytes + (s * kGroupBytes) + (q * kWpl * 4U)) ^
                           AffineSwizzle<kP>(lr)),
                      &w[r][s * kWpl]);
                }
#pragma unroll
              for (int s = 0; s < kP; ++s) {
                AffineGroupValues gv[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                  AffineGroupBits bits;
                  const auto from = static_cast<int>((g << 2U) | u);
                  bits.scale = __shfl_sync(0xFFFFFFFFU, gq[k][r][s].scale, from);
                  bits.extra = __shfl_sync(0xFFFFFFFFU, gq[k][r][s].extra, from);
                  if constexpr (std::is_same_v<T, __nv_bfloat16> && kOffset) {
                    if (scale_elem == 2U) {
                      const float sv = __uint_as_float(bits.scale << 16U);
                      const float bv =
                          (p.biases != nullptr) ? __uint_as_float(bits.extra << 16U) : 0.0f;
                      constexpr float kBiasCentre = Element2<__nv_bfloat16>::kMagicValue + 8.0f;
                      gv[r] = {.s = sv,
                               .o = fmaf(8.0f, sv, bv),
                               .centre = decode::PackPair<__nv_bfloat16>(kBiasCentre, kBiasCentre)};
                    } else {
                      gv[r] = AffineGroupOf<T>(p, bits, group_of(c0 + u, s));
                    }
                  } else {
                    gv[r] = AffineGroupOf<T>(p, bits, group_of(c0 + u, s));
                  }
                }
                float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int l = 0; l < kWpl; ++l) {
                  const int i = (s * kWpl) + l;
                  const std::uint32_t slot = (((u * 4U) + static_cast<std::uint32_t>(i)) * 4U) + q;
                  uint4 bv = make_uint4(0U, 0U, 0U, 0U);
                  if (g < cols) bv = bsplit[(g * sub_words) + (slot ^ ((g & 1U) * 4U))];
                  const std::uint32_t xb[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                  for (int step = 0; step < 2; ++step) {
                    const int j0 = 2 * step;
                    const std::uint32_t af[4] = {CodePair<T>(w[0][i], j0, gv[0].centre),
                                                 CodePair<T>(w[1][i], j0, gv[1].centre),
                                                 CodePair<T>(w[0][i], j0 + 1, gv[0].centre),
                                                 CodePair<T>(w[1][i], j0 + 1, gv[1].centre)};
                    AffineMma<T>(part, af, xb[j0], xb[j0 + 1]);
                  }
                }
                acc[0] = fmaf(gv[0].s, part[0], acc[0]);
                acc[1] = fmaf(gv[0].s, part[1], acc[1]);
                acc[2] = fmaf(gv[1].s, part[2], acc[2]);
                acc[3] = fmaf(gv[1].s, part[3], acc[3]);
                if constexpr (kOffset) {
                  const std::uint32_t col0 = 2U * q;
                  if (col0 < cols && col0 % kParts == 0U) {
                    const float sv0 = bsum[((col0 / kParts) * kPersistSumSlots) + (u * kP) +
                                           static_cast<std::uint32_t>(s)];
                    acc[0] = fmaf(gv[0].o, sv0, acc[0]);
                    acc[2] = fmaf(gv[1].o, sv0, acc[2]);
                  }
                  if (col0 + 1U < cols && (col0 + 1U) % kParts == 0U) {
                    const float sv1 = bsum[(((col0 + 1U) / kParts) * kPersistSumSlots) + (u * kP) +
                                           static_cast<std::uint32_t>(s)];
                    acc[1] = fmaf(gv[0].o, sv1, acc[1]);
                    acc[3] = fmaf(gv[1].o, sv1, acc[3]);
                  }
                }
              }
            }
          }
        }
      }
      CpAsyncWait<0>();

      const bool whole_tile = (ks_begin == 0U && ks_end == k_steps);
      const bool non_last = (ks_end < k_steps);
      const std::uint32_t cta_stride = 64U * a.rows;  // 64 floats/row/CTA (plain 64, GLU 32*2)

      const auto write_final = [&](std::uint32_t r_off, std::uint32_t t, float gate, float up) {
        const std::uint32_t n = n0 + r_off;
        if (n >= a.outputs || t >= a.rows) return;
        float* const out = a.y + (static_cast<std::uint64_t>(t) * a.y_stride) + n;
        if constexpr (kScaled) gate *= InversePow2(xscale[t]);
        if constexpr (kGlu) {
          if constexpr (kScaled) up *= InversePow2(xscale[((inputs - 1U) * a.rows) + t]);
          *out = Glu(a.glu, gate * RowScale(a.w, a.first + n), up * RowScale(a.w2, a.first2 + n),
                     a.limit);
        } else {
          (void)up;
          *out = gate * RowScale(a.w, a.first + n);
        }
      };

      if (non_last) {
        float* const my_ws = prepared.ws_partials + (static_cast<std::uint64_t>(b) * cta_stride);
        const auto pub = [&](std::uint32_t r_off, std::uint32_t t, float val) {
          if (n0 + r_off >= a.outputs || t >= a.rows) return;
          if constexpr (kGlu) {
            my_ws[(((t * 2U) + op) * 32U) + (tw * 16U) + r_off] = val;
          } else {
            my_ws[(t * 64U) + (tw * 16U) + r_off] = val;
          }
        };
        if constexpr (kParts == 2) {
          pub(g, q, acc[0] + acc[1]);
          pub(g + 8U, q, acc[2] + acc[3]);
        } else {
          pub(g, 2U * q, acc[0]);
          pub(g, (2U * q) + 1U, acc[1]);
          pub(g + 8U, 2U * q, acc[2]);
          pub(g + 8U, (2U * q) + 1U, acc[3]);
        }
        __syncthreads();
        if (threadIdx.x == 0U) {
          __threadfence();
          atomicExch(&prepared.ws_ready[b], 1);
        }
      } else {
        std::uint32_t first_cta = b;
        if (!whole_tile) {
          const std::uint64_t tile_start = static_cast<std::uint64_t>(tile_n) * k_steps;
          first_cta = static_cast<std::uint32_t>((tile_start * num_ctas) / total_iters);
          while (first_cta + 1U < b && ((static_cast<std::uint64_t>(first_cta + 1U) * total_iters) /
                                        num_ctas) <= tile_start)
            ++first_cta;
          while (first_cta > 0U &&
                 ((static_cast<std::uint64_t>(first_cta) * total_iters) / num_ctas) > tile_start)
            --first_cta;
          if (threadIdx.x == 0U) {
            for (std::uint32_t c = first_cta; c < b; ++c) {
              while (atomicAdd(&prepared.ws_ready[c], 0) == 0) {
              }
            }
            __threadfence();
          }
          __syncthreads();
        }

        if constexpr (!kGlu) {
          const auto finish = [&](std::uint32_t r_off, std::uint32_t t, float own) {
            if (n0 + r_off >= a.outputs || t >= a.rows) return;
            float sum = 0.0f;
            for (std::uint32_t c = first_cta; c < b; ++c) {
              sum += prepared.ws_partials[(static_cast<std::uint64_t>(c) * cta_stride) + (t * 64U) +
                                          (tw * 16U) + r_off];
            }
            sum += own;
            write_final(r_off, t, sum, 0.0f);
          };
          if constexpr (kParts == 2) {
            finish(g, q, acc[0] + acc[1]);
            finish(g + 8U, q, acc[2] + acc[3]);
          } else {
            finish(g, 2U * q, acc[0]);
            finish(g, (2U * q) + 1U, acc[1]);
            finish(g + 8U, 2U * q, acc[2]);
            finish(g + 8U, (2U * q) + 1U, acc[3]);
          }
        } else {
          __syncthreads();
          float* const up_smem = reinterpret_cast<float*>(persist_shared);
          if (op == 1U) {
            const auto put_up = [&](std::uint32_t r_off, std::uint32_t t, float val) {
              if (t < a.rows) up_smem[(t * 32U) + (tw * 16U) + r_off] = val;
            };
            if constexpr (kParts == 2) {
              put_up(g, q, acc[0] + acc[1]);
              put_up(g + 8U, q, acc[2] + acc[3]);
            } else {
              put_up(g, 2U * q, acc[0]);
              put_up(g, (2U * q) + 1U, acc[1]);
              put_up(g + 8U, 2U * q, acc[2]);
              put_up(g + 8U, (2U * q) + 1U, acc[3]);
            }
          }
          __syncthreads();
          if (op == 0U) {
            const auto finish_glu = [&](std::uint32_t r_off, std::uint32_t t, float own_gate) {
              if (n0 + r_off >= a.outputs || t >= a.rows) return;
              float gate = 0.0f;
              float up = 0.0f;
              const std::uint32_t loc = (tw * 16U) + r_off;
              for (std::uint32_t c = first_cta; c < b; ++c) {
                const float* const ws =
                    prepared.ws_partials + (static_cast<std::uint64_t>(c) * cta_stride);
                gate += ws[(t * 2U * 32U) + loc];
                up += ws[(((t * 2U) + 1U) * 32U) + loc];
              }
              gate += own_gate;
              up += up_smem[(t * 32U) + loc];
              write_final(r_off, t, gate, up);
            };
            if constexpr (kParts == 2) {
              finish_glu(g, q, acc[0] + acc[1]);
              finish_glu(g + 8U, q, acc[2] + acc[3]);
            } else {
              finish_glu(g, 2U * q, acc[0]);
              finish_glu(g, (2U * q) + 1U, acc[1]);
              finish_glu(g + 8U, 2U * q, acc[2]);
              finish_glu(g + 8U, (2U * q) + 1U, acc[3]);
            }
          }
        }
      }
    }
  }
#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
#else
  (void)a;
  __trap();
#endif
}

template <class T, int kP, bool kGlu, bool kOffset>
std::uint32_t AffinePersistOptin() {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v != 0) return v > 0 ? static_cast<std::uint32_t>(v) : 0U;
  }
  int optin = 0;
  const bool ok =
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
          cudaSuccess &&
      static_cast<std::uint32_t>(optin) >= kPersistCodesBytes &&
      cudaFuncSetAttribute(AffinePersistentVectorKernel<T, kP, kGlu, kOffset>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, optin) == cudaSuccess;
  if (device < 16) cache[device].store(ok ? optin : -1, std::memory_order_relaxed);
  return ok ? static_cast<std::uint32_t>(optin) : 0U;
}

// The current device's SMs, capabilities, L2 and per-SM shared memory budgets.
struct AffineDevice {
  int sms = 0;
  int arch = 0;  // major * 10 + minor
  bool mma = false;
  bool clusters = false;
  std::uint64_t l2_bytes = 0;
  std::uint64_t smem_per_sm = 0;
};
AffineDevice AffineDeviceOf() {
  // (arch << 16 | sms) + 1, negated without mma; 0 unknown
  static std::atomic<int> cache[16] = {};
  // l2_cache_bytes + 1 (0 = uncached, 1 = unavailable/zero)
  static std::atomic<std::uint64_t> l2_cache[16] = {};
  // smem_per_sm + 1 (0 = uncached, 1 = unavailable/zero)
  static std::atomic<std::uint64_t> smem_cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return {};
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_acquire);
    if (v != 0) {
      const int packed = (v > 0 ? v : -v) - 1;
      const int arch = packed >> 16;
      const std::uint64_t cached_l2 = l2_cache[device].load(std::memory_order_relaxed);
      const std::uint64_t cached_smem = smem_cache[device].load(std::memory_order_relaxed);
      return {.sms = packed & 0xFFFF,
              .arch = arch,
              .mma = v > 0,
              .clusters = (execution::FeaturesForArch(static_cast<std::uint32_t>(arch)) &
                           execution::kClusters) != 0U,
              .l2_bytes = cached_l2 > 0U ? cached_l2 - 1U : 0U,
              .smem_per_sm = cached_smem > 0U ? cached_smem - 1U : 0U};
    }
  }
  int sms = 0;
  int major = 0;
  int minor = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
      sms < 0 || sms > 0xFFFF)
    return {};
  int l2 = 0;
  if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) != cudaSuccess || l2 < 0) {
    l2 = 0;
    (void)cudaGetLastError();
  }
  int smem_sm = 0;
  if (cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device) !=
          cudaSuccess ||
      smem_sm < 0) {
    smem_sm = 0;
    (void)cudaGetLastError();
  }
  const int arch = (major * 10) + minor;
  const std::uint32_t features = execution::FeaturesForArch(static_cast<std::uint32_t>(arch));
  const AffineDevice d{.sms = sms,
                       .arch = arch,
                       .mma = (features & execution::kF16Mma) != 0U,
                       .clusters = (features & execution::kClusters) != 0U,
                       .l2_bytes = static_cast<std::uint64_t>(l2),
                       .smem_per_sm = static_cast<std::uint64_t>(smem_sm)};
  const int packed = ((d.arch << 16) | sms) + 1;
  if (device < 16) {
    l2_cache[device].store(d.l2_bytes + 1U, std::memory_order_relaxed);
    smem_cache[device].store(d.smem_per_sm + 1U, std::memory_order_relaxed);
    cache[device].store(d.mma ? packed : -packed, std::memory_order_release);
  }
  return d;
}

// Runtime L2-derived working-set budgets (half to 2/3 of L2, clamped to
// [2 MiB, 64 MiB] for swizzle groups; 5/6 of L2 for atomic combine slices).
inline std::uint64_t AffineL2WorkingSetBytes(const AffineDevice& d) {
  return d.l2_bytes > 0U
             ? std::clamp<std::uint64_t>((d.l2_bytes * 2U) / 3U, 2ULL << 20U, 64ULL << 20U)
             : (16ULL << 20U);
}
inline std::uint64_t AffineL2AtomicSliceBytes(const AffineDevice& d) {
  return d.l2_bytes > 0U ? (d.l2_bytes * 5U) / 6U : (20ULL << 20U);
}
inline std::uint64_t AffineMinWideCtas(const AffineDevice& d) {
  return d.sms > 0 ? static_cast<std::uint64_t>(d.sms) : 48U;
}
inline std::uint32_t AffineDensePipeL2Group(std::uint32_t grid_m, std::uint32_t bm, std::uint32_t k,
                                            const AffineDevice& d) {
  const std::uint64_t tile_bytes = static_cast<std::uint64_t>(bm) * k * 2U;
  const std::uint64_t budget = AffineL2WorkingSetBytes(d);
  const std::uint32_t from_l2 =
      tile_bytes > 0U
          ? static_cast<std::uint32_t>(std::min<std::uint64_t>(grid_m, budget / tile_bytes))
          : grid_m;
  return std::max(std::min(grid_m, 4U), from_l2);
}

// Groups a chunk of kAffineChunk values (1, 2 or 4), or 0 (VectorKernel's).
std::uint32_t AffineGroupsPerChunk(const Operand& p) {
  if (p.bits != 4 || p.group == 0 || p.group % 32U != 0 || p.k % p.group != 0 ||
      p.k % kAffineChunk != 0)
    return 0;
  if (reinterpret_cast<std::uintptr_t>(p.data) % 16U != 0 || p.row_bytes % 16U != 0) return 0;
  return p.group % 128U == 0 ? 1U : p.group == 64U ? 2U : p.group == 32U ? 4U : 0U;
}

template <bool kGlu>
bool TryLaunchAffineBiasVector(const Args& a, Stream stream);

// The F32 vector kernels, for what the tensor-core form does not take.
template <bool kGlu>
Status LaunchAffineFallback(const Args& a, Stream stream, bool allow_bias_vec = true) {
  if (allow_bias_vec && TryLaunchAffineBiasVector<kGlu>(a, stream)) {
    return Launched(kGlu ? "llmp.decode.vector_glu" : "llmp.decode.vector");
  }
  if constexpr (kGlu) {
    return LaunchVectorGlu<AffineSplit, AffineSplit>(a, stream);
  } else {
    return LaunchVector<AffineSplit>(a, stream);
  }
}

// At most two resident blocks an SM (the staged input takes the rest of its
// shared memory).
inline constexpr int kAffineResidentBlocks = 2;

// The device's opt-in for a kernel's shared memory and its resident blocks
// an SM: the one-n-tile instance's, so the shape chosen from it never
// depends on the rows. 0 when the device cannot hold a block.
// Returns the shared bytes a block of the instance may take (the device's
// opt-in), 0 when it cannot hold the codes' stages.
template <class T, int kMt, int kNt, int kP, bool kGlu, bool kOffset, int kInput = kAffineInputOwn>
std::uint32_t AffinePrepare() {
  static std::atomic<int> cache[16] = {};  // bytes, -1 refused, 0 unknown
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v != 0) return v > 0 ? static_cast<std::uint32_t>(v) : 0U;
  }
  int optin = 0;
  const bool ok =
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
          cudaSuccess &&
      static_cast<std::uint32_t>(optin) >= kAffineSharedBytes<kMt> &&
      cudaFuncSetAttribute(AffineVectorKernel<T, kMt, kNt, kP, kGlu, kOffset, kInput>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, optin) == cudaSuccess;
  if (device < 16) cache[device].store(ok ? optin : -1, std::memory_order_relaxed);
  return ok ? static_cast<std::uint32_t>(optin) : 0U;
}
template <class T, int kNt, int kP, bool kGlu, bool kOffset>
std::uint32_t AffinePrepareStreamK() {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v != 0) return v > 0 ? static_cast<std::uint32_t>(v) : 0U;
  }
  int optin = 0;
  const bool ok =
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
          cudaSuccess &&
      static_cast<std::uint32_t>(optin) >= kAffineSharedBytes<1> &&
      cudaFuncSetAttribute(AffineStreamKKernel<T, kNt, kP, kGlu, kOffset>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, optin) == cudaSuccess;
  if (device < 16) cache[device].store(ok ? optin : -1, std::memory_order_relaxed);
  return ok ? static_cast<std::uint32_t>(optin) : 0U;
}
template <class T, int kMt, int kP, bool kGlu, bool kOffset>
int AffineBlocksPerSm() {
  static std::atomic<int> cache[16] = {};  // blocks + 1; 0 unknown
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v != 0) return v - 1;
  }
  int blocks = 0;
  constexpr int kNt = AffineSmallestNt(kMt);
  if (AffinePrepare<T, kMt, kNt, kP, kGlu, kOffset>() == 0 ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks, AffineVectorKernel<T, kMt, kNt, kP, kGlu, kOffset, kAffineInputOwn>,
          kAffineWarps * 32, kAffineSharedBytes<kMt>) != cudaSuccess ||
      blocks < 0)
    blocks = 0;
  blocks = std::min(blocks, kAffineResidentBlocks);
  if (device < 16) cache[device].store(blocks + 1, std::memory_order_relaxed);
  return blocks;
}
// The shared bytes a block may give its staged input: what the codes leave
// of the device's share of an SM for AffineBlocksPerSm's blocks (so the
// residency, and the shape chosen from it, never depends on the rows).
template <class T, int kMt, int kP, bool kGlu, bool kOffset>
std::uint32_t AffineXBytes(std::uint32_t optin) {
  static std::atomic<int> cache[16] = {};  // bytes + 1; 0 unknown
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v != 0) return static_cast<std::uint32_t>(v - 1);
  }
  const int blocks = AffineBlocksPerSm<T, kMt, kP, kGlu, kOffset>();
  int sm = 0;
  int reserved = 0;
  if (blocks < 1 ||
      cudaDeviceGetAttribute(&sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device) !=
          cudaSuccess ||
      cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, device) !=
          cudaSuccess)
    return 0;
  const std::uint32_t per_block =
      std::min(optin, static_cast<std::uint32_t>(std::max(0, (sm / blocks) - reserved)));
  constexpr std::uint32_t kBytes = kAffineSharedBytes<kMt>;
  const std::uint32_t bytes = per_block > kBytes ? per_block - kBytes : 0U;
  if (device < 16) cache[device].store(static_cast<int>(bytes) + 1, std::memory_order_relaxed);
  return bytes;
}

// Launches an instance, programmatically (PDL) where the device and the
// instance's binary take it (sm_90 on): its prologue overlaps the previous
// kernel's tail. false when the launch fails.
// F11-3: cluster > 1 launches grid.y blocks a cluster (sm_90 on; the
// caller's AffineClusterOf); every launch takes PDL where it can.
template <std::uint32_t kBlockThreads = kAffineWarps * 32U, class... Params, class... Values>
bool AffineLaunch(void (*kernel)(Params...), dim3 grid, std::uint32_t bytes, cudaStream_t s,
                  std::uint32_t cluster, const Values&... values) {
  // Per device: the instances share one binary, so its version is theirs.
  static std::atomic<int> cache[16] = {};  // 2 programmatic, 1 not, 0 unknown
  int device = 0;
  bool programmatic = false;
  if (cudaGetDevice(&device) == cudaSuccess && device >= 0) {
    const int v = device < 16 ? cache[device].load(std::memory_order_relaxed) : 0;
    if (v != 0) {
      programmatic = v == 2;
    } else {
      cudaFuncAttributes attributes{};
      programmatic = ::llmp::kernels::device::SupportsPdl(device) &&
                     cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess &&
                     attributes.binaryVersion >= 90 && attributes.ptxVersion >= 90;
      if (device < 16) cache[device].store(programmatic ? 2 : 1, std::memory_order_relaxed);
    }
  }
  if (programmatic || cluster > 1U) {
    cudaLaunchAttribute attributes[2] = {};
    unsigned int count = 0;
    if (programmatic) {
      attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attributes[count].val.programmaticStreamSerializationAllowed = 1;
      ++count;
    }
    if (cluster > 1U) {
      attributes[count].id = cudaLaunchAttributeClusterDimension;
      attributes[count].val.clusterDim.x = 1;
      attributes[count].val.clusterDim.y = cluster;
      attributes[count].val.clusterDim.z = 1;
      ++count;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = dim3(kBlockThreads);
    config.dynamicSmemBytes = bytes;
    config.stream = s;
    config.attrs = attributes;
    config.numAttrs = count;
    if (cudaLaunchKernelEx(&config, kernel, values...) == cudaSuccess) return true;
    (void)cudaGetLastError();  // the fallback reports its own launch
    return false;
  }
  kernel<<<grid, kBlockThreads, bytes, s>>>(values...);
  return true;
}

// A launch's split-K (warps a tile, which sets the summation order). Chosen
// by N, K, the format and the device only, never by rows: the split whose
// last wave of blocks wastes the least of the device (blocks are equal
// work), the smaller split on near ties. K is split only while the grid
// is below one wave of blocks: every block converts the whole input, so
// past that a split multiplies the input's work (K 2560, N 16384, MLX
// groups of 32 at 16 rows took split 4 for a fuller last wave and ran at
// 0.92 of the F32 kernel, 3.9x below N 12288's split 1; F11-2b review). A
// warp keeps at least 4 chunks of K. 0: no split fits the device.
// Inputs the kernel splits: a GLU's up may read its own.
std::uint32_t AffineInputs(const Args& a) {
  return ((a.x2 != nullptr && a.x2 != a.x) || (a.order2 != nullptr && a.order2 != a.order)) ? 2U
                                                                                            : 1U;
}

// Materializes act-order (D-133) permuted inputs into gather_scratch when a
// product falls back to a kernel that does not fuse gathering into
// AffinePrepareKernel (e.g. kAffineInputOwn, F32 VectorKernel, or g32 direct).
template <bool kGlu>
Status MaterializePermutedInput(Args& a, Stream stream) {
  if (a.order == nullptr) {
    if constexpr (kGlu) {
      if (a.order2 != nullptr) {
        return std::unexpected("permuted product: gate order required when up order is set");
      }
    }
    return {};
  }
  if (a.gather_scratch == nullptr) {
    return std::unexpected("permuted product: gather_scratch required for fallback path");
  }
  if (auto ok = LaunchGatherColumns({.order = a.order,
                                     .k = a.w.k,
                                     .x = a.x,
                                     .rows = a.rows,
                                     .x_stride = a.x_stride,
                                     .out = a.gather_scratch},
                                    stream);
      !ok) {
    return ok;
  }
  const float* x2_out = nullptr;
  if constexpr (kGlu) {
    const bool distinct_order = a.order2 != nullptr && a.order2 != a.order;
    const bool distinct_x = a.x2 != nullptr && a.x2 != a.x;
    if (distinct_order || distinct_x) {
      float* second = a.gather_scratch + (static_cast<std::uint64_t>(a.rows) * a.w.k);
      if (auto ok = LaunchGatherColumns({.order = a.order2 != nullptr ? a.order2 : a.order,
                                         .k = a.w.k,
                                         .x = a.x2 != nullptr ? a.x2 : a.x,
                                         .rows = a.rows,
                                         .x_stride = a.x_stride,
                                         .out = second},
                                        stream);
          !ok) {
        return ok;
      }
      x2_out = second;
    }
  }
  a.x = a.gather_scratch;
  a.x2 = x2_out;
  a.x_stride = a.w.k;
  a.order = nullptr;
  a.order2 = nullptr;
  return {};
}
// F16 tiles prescale each input row by a power of two (its inverse folded
// into the output), one F32 a row and input after the input's other room.
template <class T>
std::uint32_t AffineScaleBytes(std::uint32_t inputs, std::uint32_t rows) {
  return std::is_same_v<T, __half> ? inputs * rows * 4U : 0U;
}
template <class T, int kMt, int kP, bool kGlu, bool kOffset>
std::uint32_t AffineSplitOf(const Args& a, int sms) {
  constexpr std::uint32_t kWays = kGlu ? 2U : 1U;
  const std::uint32_t chunks = a.w.k / kAffineChunk;
  const int resident = AffineBlocksPerSm<T, kMt, kP, kGlu, kOffset>();
  if (resident < 1) return 0;
  const std::uint64_t tiles = (a.outputs + (16U * kMt) - 1U) / (16U * kMt);
  const auto slots =
      static_cast<std::uint64_t>(std::max(sms, 1)) * static_cast<std::uint64_t>(resident);
  const std::uint32_t optin = AffinePrepare<T, kMt, AffineSmallestNt(kMt), kP, kGlu, kOffset>();
  const std::uint64_t blocks1 = (tiles + (kAffineWarps / kWays) - 1U) / (kAffineWarps / kWays);
  // One chunk's split inputs at the most rows (the split never depends on
  // the rows) within the shared memory, and 4 chunks a warp.
  const auto fits = [&](std::uint32_t split) {
    const std::uint32_t most = AffineInputs(a) * split * kMaxVectorRows;
    return (split == 1U || chunks >= split * 4U) &&
           kAffineSharedBytes<kMt> + (most * Element2<T>::kParts * 256U) +
                   (kOffset ? most * 64U : 0U) +
                   AffineScaleBytes<T>(AffineInputs(a), kMaxVectorRows) <=
               optin;
  };
  if (a.vector_split != 0U)  // forced (benchmarks): only the hard limits
    return a.vector_split <= kAffineWarps / kWays && std::has_single_bit(a.vector_split) &&
                   fits(a.vector_split)
               ? a.vector_split
               : 0U;
  std::uint32_t best = 0;
  double best_use = -1.0;
  std::uint64_t last_blocks = 0;  // the previous split's
  for (std::uint32_t split = 1; split * kWays <= kAffineWarps; split *= 2U) {
    if (!fits(split)) break;
    if (split > 1U && last_blocks >= slots) break;
    // A shape below one block an SM at one warp a tile splits K only while
    // its blocks still find an SM each: past that a split doubles SMs up
    // (resident blocks share an SM's bandwidth) and only adds input splits.
    if (split > 1U && blocks1 < static_cast<std::uint64_t>(sms) &&
        ((tiles + (kAffineWarps / (split * kWays)) - 1U) / (kAffineWarps / (split * kWays))) >
            static_cast<std::uint64_t>(sms))
      break;
    const std::uint64_t per_block = kAffineWarps / (split * kWays);
    const std::uint64_t blocks = (tiles + per_block - 1U) / per_block;
    last_blocks = blocks;
    const std::uint64_t waves = (blocks + slots - 1U) / slots;
    // The device's share of the waves' warp time that does work.
    const double use =
        static_cast<double>(tiles * kWays * chunks) /
        static_cast<double>(waves * slots * kAffineWarps * ((chunks + split - 1U) / split));
    if (use > best_use + 0.03) {
      best_use = use;
      best = split;
    }
  }
  return best;
}

// F11-3: the blocks a tile group's K is split over, as one thread-block
// cluster (sm_90 on: block 0 adds the others' sums through distributed shared
// memory, in block order). Chosen by N, K, the format, the split and the
// device only, never by rows: the power of two up to kAffineMaxCluster
// whose last wave of blocks wastes the least of the device's resident
// blocks, the smaller on near ties; each warp keeps at least 4 chunks of K.
// A block's work is its K share, so unlike the warp split (AffineSplitOf) it
// adds no shared memory and keeps the residency: Llama 3.3 70B's 8192-row
// products at 2 blocks an SM on a GB10 ran their last third of a wave of 128
// blocks at about half the device's bandwidth. Clusters of 3, which fill
// those waves exactly, measured slower than 2 and 4 on the GB10 (q_proj 167
// against 159 us, down_proj 577 against 551; m35-f11-3/README.md), so the
// rule takes powers of two only (3 stays a forced benchmark size).
inline constexpr std::uint32_t kAffineMaxCluster = 4;
template <class T, int kMt, int kP, bool kGlu, bool kOffset>
std::uint32_t AffineClusterOf(const Args& a, std::uint32_t split, int sms) {
  constexpr std::uint32_t kWays = kGlu ? 2U : 1U;
  const std::uint32_t chunks = a.w.k / kAffineChunk;
  const auto fits = [&](std::uint32_t c) {
    if (c == 1U) return true;
    // Cluster 8 pays 7 cross-SM DSMEM reads; require >= 4 stages/block (16 chunks)
    // for single-part Half1 and BF16 (both zero-point and bias-mode kOffset) so
    // short-K projections (K=6144/8192) stay on cluster 1..2 with direct-register
    // epilogue while long-K projections (K>=16384, e.g. down_proj) eliminate
    // their wave tail. For bias-mode BF16 (MLX g64), also require >= 3 stages/block
    // (12 chunks) for cluster 4 so wide-N/short-K projections (e.g. gate_up K=5120
    // with 544 CTAs already filling 5.7 waves) do not multiply CTA & DSMEM sync
    // overhead by 4x with only 2.5 stages/block.
    if ((std::is_same_v<T, Half1> || std::is_same_v<T, __nv_bfloat16>) && c >= 8U)
      return chunks >= c * split * 16U;
    if constexpr (std::is_same_v<T, __nv_bfloat16> && kOffset) {
      if (c >= 4U) return chunks >= c * split * 12U;
    }
    return chunks >= c * split * 4U;
  };
  const std::uint32_t max_cluster =
      (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, Half1>) ? 8U : kAffineMaxCluster;
  if (!AffineDeviceOf().clusters) return 1U;
  if (a.vector_cluster != 0U)  // forced (benchmarks): only the hard limits
    return a.vector_cluster <= max_cluster && fits(a.vector_cluster) ? a.vector_cluster : 1U;
  // A GLU over groups of 32 gained nothing (2,158 against 2,163 us at 4 rows,
  // ranges overlapping; its tiles are below the F32 kernel's bandwidth, not
  // wave-bound): it keeps one block a tile group (F11-3's speed rule).
  if (kGlu && kP == 4) return 1U;
  const int resident = AffineBlocksPerSm<T, kMt, kP, kGlu, kOffset>();
  if (resident < 1 || sms < 1) return 1U;
  const std::uint64_t slots =
      static_cast<std::uint64_t>(sms) * static_cast<std::uint64_t>(resident);
  const std::uint64_t per_block = kAffineWarps / (split * kWays);
  const std::uint64_t groups =
      (((a.outputs + (16U * kMt) - 1U) / (16U * kMt)) + per_block - 1U) / per_block;
  std::uint32_t best = 1;
  double best_use = -1.0;
  const auto sm_count = static_cast<std::uint64_t>(sms);
  const bool tiny_n = std::is_same_v<T, __nv_bfloat16> && groups * 2U < sm_count;
  for (std::uint32_t c = 1; c <= max_cluster; c *= 2U) {
    if (!(tiny_n ? (c == 1U || chunks >= c * split * 2U) : fits(c))) break;
    const std::uint64_t blocks = groups * c;
    const std::uint64_t waves = (blocks + slots - 1U) / slots;
    const double use = static_cast<double>(blocks) / static_cast<double>(waves * slots);
    if (use > best_use + 0.03) {
      best_use = use;
      best = c;
    }
  }
  return best;
}

bool AffineOffset(const Operand& p) {
  return (p.scale_type & kAffineZeroPoint) == 0 && (p.scale_type & kAffineI8Inputs) == 0 &&
         p.biases != nullptr;
}

// Whether the weight's shape takes the tensor-core form by default: the
// device's measured table (affine_tiles.h) by the product's codes, the
// tiles' form and kind, and, for kAutoRows only, the rows.
template <bool kGlu>
AffineTilesKind AffineKindOf(const Args& a) {
  return !kGlu                   ? AffineTilesKind::kPlain
         : AffineInputs(a) == 1U ? AffineTilesKind::kGlu
                                 : AffineTilesKind::kGlu2;
}
template <bool kGlu>
std::uint64_t AffineCodes(const Args& a) {
  return static_cast<std::uint64_t>(a.outputs) * a.w.k / 2U * (kGlu ? 2U : 1U);
}
template <class T, int kP, bool kGlu, bool kOffset>
bool TryLaunchAffinePersistent(const Args& a, int sms, cudaStream_t s) {
  if constexpr (kGlu || kP != 1)
    return false;  // AffineVectorKernel (.tiles.prep) wins on GLU and group<=64
  const std::uint32_t max_ctas = static_cast<std::uint32_t>(std::max(sms, 0)) *
                                 static_cast<std::uint32_t>(kPersistBlocksPerSm);
  if (max_ctas < 1U || max_ctas > kAffinePersistMaxCtas) return false;
  if (a.vector_path != VectorPath::kAutoRows) return false;
  if (a.c != nullptr) return false;
  if (a.vector_split != 0U || a.vector_cluster != 0U || a.vector_input != 0U) return false;
  if (a.rows * Element2<T>::kParts > 8U) return false;
  if (a.w.k % (kPersistStageChunks * kAffineChunk) != 0U) return false;
  const std::uint32_t inputs = AffineInputs(a);
  if (a.prepared == nullptr || reinterpret_cast<std::uintptr_t>(a.prepared) % 16U != 0 ||
      a.prepared_bytes < AffinePreparedBytes(a.w.k, a.rows, inputs))
    return false;
  const std::uint32_t optin = AffinePersistOptin<T, kP, kGlu, kOffset>();
  if (optin == 0U) return false;
  const std::uint32_t ring_parts =
      inputs * a.rows * Element2<T>::kParts * kPersistStageChunks * 16U;
  const std::uint32_t ring_sums = kOffset ? inputs * a.rows * kPersistSumSlots : 0U;
  const std::uint32_t smem = kPersistCodesBytes +
                             (kPersistStages * ((ring_parts * 16U) + (ring_sums * 4U))) +
                             AffineScaleBytes<T>(inputs, a.rows);
  // Require 2 resident blocks/SM so all max_ctas CTAs are simultaneously resident (deadlock-free).
  if (smem > optin || (smem * static_cast<std::uint32_t>(kPersistBlocksPerSm)) > optin)
    return false;
  int active = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &active, AffinePersistentVectorKernel<T, kP, kGlu, kOffset>, kPersistWarps * 32,
          static_cast<std::size_t>(smem)) != cudaSuccess ||
      active < kPersistBlocksPerSm)
    return false;
  constexpr std::uint32_t kWays = kGlu ? 2U : 1U;
  constexpr std::uint32_t kTileOut = (kPersistWarps / kWays) * 16U;
  const std::uint32_t n_tiles = (a.outputs + kTileOut - 1U) / kTileOut;
  if (n_tiles >= 512U) return false;
  const std::uint32_t k_steps = (a.w.k / kAffineChunk) / kPersistStageChunks;
  const std::uint64_t total_iters = static_cast<std::uint64_t>(n_tiles) * k_steps;
  if (total_iters == 0U || total_iters >= static_cast<std::uint64_t>(max_ctas) * 64U) return false;
  const auto grid_x = static_cast<std::uint32_t>(std::min<std::uint64_t>(max_ctas, total_iters));
  constexpr std::uint32_t kPrepChunks = AffinePrepareBlockChunks<T>();
  const dim3 prep_grid((a.w.k / kAffineChunk + kPrepChunks - 1U) / kPrepChunks, a.rows, inputs);
  const std::uint32_t* const ord2 = a.order2 != nullptr ? a.order2 : a.order;
  if (!AffineLaunch<AffinePrepareBlockThreads<T>()>(
          AffinePrepareKernel<T, kP, kOffset>, prep_grid, 0, s, 1U, a.x,
          (inputs == 2U && a.x2 != nullptr) ? a.x2 : a.x, a.x_stride, a.w.k, a.rows, a.prepared,
          a.order, ord2, static_cast<const std::uint32_t*>(nullptr),
          static_cast<const std::uint32_t*>(nullptr)))
    return false;
  return AffineLaunch<kPersistWarps * 32U>(AffinePersistentVectorKernel<T, kP, kGlu, kOffset>,
                                           dim3(grid_x, 1U, 1U), smem, s, 1U, a);
}

template <class T, int kMt, int kP, bool kGlu, bool kOffset>
Status LaunchAffineVectorAs(const Args& a, int sms, Stream stream) {
  auto* s = static_cast<cudaStream_t>(stream);
  if constexpr (kMt == 1) {
    // For single-part Half1 and zero-point BF16, AffineVectorKernel with
    // cluster <= 8 eliminates wave tails without ws_ready spin-waits and runs
    // at 92 regs vs 164 regs (16-24 us/layer faster on C2/C4 o_proj).
    if constexpr (!std::is_same_v<T, Half1> && !(std::is_same_v<T, __nv_bfloat16> && !kOffset)) {
      if (AffineDeviceOf().clusters && TryLaunchAffinePersistent<T, kP, kGlu, kOffset>(a, sms, s)) {
        return Launched(kGlu ? "llmp.decode.vector_glu" : "llmp.decode.vector");
      }
    }
  }
  const std::uint32_t split = AffineSplitOf<T, kMt, kP, kGlu, kOffset>(a, sms);
  if (split == 0) {
    Args fb = a;
    if (auto ok = MaterializePermutedInput<kGlu>(fb, stream); !ok) return ok;
    return LaunchAffineFallback<kGlu>(fb, stream);
  }
  constexpr std::uint32_t kWays = kGlu ? 2U : 1U;
  const std::uint32_t tiles = (a.outputs + (16U * kMt) - 1U) / (16U * kMt);
  const std::uint32_t per_block = kAffineWarps / (split * kWays);
  const std::uint32_t cluster = AffineClusterOf<T, kMt, kP, kGlu, kOffset>(a, split, sms);
  const dim3 grid((tiles + per_block - 1U) / per_block, cluster);
  // n-tiles of columns: a row's parts each a column.
  // The input rows staged for the block: as many as the device's shared
  // memory beyond the codes' takes (a GLU's separate up input is not staged).
  const auto launch = [&]<int kNt>() {
    const std::uint32_t optin = AffinePrepare<T, kMt, kNt, kP, kGlu, kOffset>();
    if (optin == 0) return false;
    constexpr std::uint32_t kRowBytes = kAffineStages * kAffineStageChunks * kAffineChunk * 4U;
    const std::uint32_t budget = AffineXBytes<T, kMt, kP, kGlu, kOffset>(optin);
    // F11-2d: the input prepared once for every block, when the caller gave
    // the scratch and a ring of kAffineStages stages of its parts and sums
    // fits beside the codes (the residency stays the codes' own).
    const std::uint32_t inputs = AffineInputs(a);
    const std::uint32_t ring =
        kAffineStages *
            ((inputs * split * a.rows * Element2<T>::kParts * kAffineStageChunks * 256U) +
             (kOffset ? inputs * split * a.rows * 16U * 4U : 0U)) +
        AffineScaleBytes<T>(inputs, a.rows);
    // vector_input (benchmarks): 1 each block's own, 2 the ring, 3 global,
    // 4 prepared (the ring where it fits, else global) at any size.
    // By the device's measured table (affine_tiles.h), unless forced.
    // For single-part BF16 (kParts == 1) on non-tiny projections, prefer prepared
    // ring input across all decode batch sizes (eliminates per-block convert()
    // and extra __syncthreads() while keeping 2 blocks/SM and SMEM-staged inputs).
    const bool single_part_prepared =
        (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, Half1>) &&
        (static_cast<std::uint64_t>(grid.x) * cluster >= 16U);
    const bool prepared =
        a.vector_input != 1U && a.prepared != nullptr &&
        (a.vector_input != 0U || single_part_prepared ||
         AffinePreparedRule(AffineDeviceOf().arch, sms, kP, kOffset, AffineKindOf<kGlu>(a),
                            AffineCodes<kGlu>(a), a.rows)) &&
        reinterpret_cast<std::uintptr_t>(a.prepared) % 16U == 0 &&
        a.prepared_bytes >= AffinePreparedBytes(a.w.k, a.rows, inputs);
    const bool use_ring =
        a.vector_input == 2U || ((a.vector_input == 0U || a.vector_input == 4U) && ring <= budget);
    if (prepared && (a.vector_input != 2U || ring <= budget)) {
      constexpr std::uint32_t kPrepChunks = AffinePrepareBlockChunks<T>();
      const dim3 prep_grid((a.w.k / kAffineChunk + kPrepChunks - 1U) / kPrepChunks, a.rows, inputs);
      const auto product = [&]<int kInput>(std::uint32_t bytes) {
        if (AffinePrepare<T, kMt, kNt, kP, kGlu, kOffset, kInput>() == 0 || bytes > optin)
          return false;
        const std::uint32_t* const ord2 = a.order2 != nullptr ? a.order2 : a.order;
        if (!AffineLaunch<AffinePrepareBlockThreads<T>()>(
                AffinePrepareKernel<T, kP, kOffset>, prep_grid, 0, s, 1U, a.x,
                (inputs == 2U && a.x2 != nullptr) ? a.x2 : a.x, a.x_stride, a.w.k, a.rows,
                a.prepared, a.order, ord2, static_cast<const std::uint32_t*>(nullptr),
                static_cast<const std::uint32_t*>(nullptr)))
          return false;
        return AffineLaunch(AffineVectorKernel<T, kMt, kNt, kP, kGlu, kOffset, kInput>, grid, bytes,
                            s, cluster, a, split, 0U, kAffineStageChunks);
      };
      if (use_ring)
        return product.template operator()<kAffineInputRing>(kAffineSharedBytes<kMt> + ring);
      return product.template operator()<kAffineInputGlobal>(kAffineSharedBytes<kMt> +
                                                             AffineScaleBytes<T>(inputs, a.rows));
    }
    // The split inputs first, for a stage's chunks if they fit (else two,
    // else one: AffineSplitOf keeps one chunk's room at 16 rows), then the
    // staged rows. Check shared memory fit before materializing any act-order
    // permutation so a failed fit does not enqueue a duplicate gather kernel.
    const std::uint32_t parts = inputs * split * a.rows * Element2<T>::kParts;
    const std::uint32_t sums =
        (kOffset ? inputs * split * a.rows * 16U * 4U : 0U) + AffineScaleBytes<T>(inputs, a.rows);
    std::uint32_t sub = kAffineStageChunks;
    while (sub > 1U && (parts * sub * 256U) + sums > budget) sub /= 2U;
    const std::uint32_t need = (parts * sub * 256U) + sums;
    std::uint32_t xrows = 0;
    if (!std::is_same_v<T, __nv_bfloat16> && inputs == 1U && budget > need)
      xrows = min(a.rows, (budget - need) / (kRowBytes * split));
    const std::uint32_t bytes = kAffineSharedBytes<kMt> + (xrows * split * kRowBytes) + need;
    if (bytes > optin) return false;
    // Non-prepared path (each block converts its own input): materialize any
    // act-order permutation into gather_scratch first.
    Args own = a;
    if (!MaterializePermutedInput<kGlu>(own, stream).has_value()) return false;
    if constexpr (kMt == 1) {
      const int resident = AffineBlocksPerSm<T, 1, kP, kGlu, kOffset>();
      const std::uint32_t slots =
          static_cast<std::uint32_t>(std::max(sms, 1) * std::max(resident, 1));
      const std::uint32_t groups = grid.x;
      const std::uint32_t chunks = own.w.k / kAffineChunk;
      const std::uint32_t stages_per_group =
          (chunks + kAffineStageChunks - 1U) / kAffineStageChunks;
      const std::uint64_t total_stages = static_cast<std::uint64_t>(groups) * stages_per_group;
      const std::uint64_t std_blocks = static_cast<std::uint64_t>(groups) * cluster;
      const std::uint64_t std_waves = (std_blocks + slots - 1U) / slots;
      const bool underused = (std_blocks < slots) || (std_blocks * 10U < std_waves * slots * 9U);
      const bool wide_possible = !kGlu && AffineWideRule(AffineDeviceOf().arch, sms, kP, kOffset,
                                                         AffineKindOf<kGlu>(own), own.w.k, 8U);
      if (split == 1U && own.c == nullptr && own.vector_cluster == 0U && own.vector_split == 0U &&
          own.vector_input <= 1U && own.vector_mtile == 0U && !wide_possible && slots > 0U &&
          slots <= kAffineMaxStreamKBlocks && total_stages >= slots && stages_per_group >= 2U &&
          underused && own.prepared != nullptr &&
          reinterpret_cast<std::uintptr_t>(own.prepared) % 16U == 0 &&
          own.prepared_bytes >= AffineStreamKBytes(own.rows)) {
        const std::uint32_t optin_sk = AffinePrepareStreamK<T, kNt, kP, kGlu, kOffset>();
        if (optin_sk != 0U && bytes <= optin_sk) {
          if (AffineLaunch(AffineStreamKKernel<T, kNt, kP, kGlu, kOffset>, dim3(slots), bytes, s,
                           1U, own, xrows, sub, groups, stages_per_group) &&
              AffineLaunch(AffineStreamKReduceKernel<T, kGlu>, dim3(slots), 0U, s, 1U, own, groups,
                           stages_per_group)) {
            return true;
          }
        }
      }
    }
    return AffineLaunch(AffineVectorKernel<T, kMt, kNt, kP, kGlu, kOffset, kAffineInputOwn>, grid,
                        bytes, s, cluster, own, split, xrows, sub);
  };
  constexpr std::uint32_t kParts = Element2<T>::kParts;
  const std::uint32_t columns = (a.rows * kParts) + 7U;
  static_assert(kMaxVectorRows * kParts <= 32U, "16 rows' parts fill four n-tiles");
  bool ok = false;
  if constexpr (kMt == 1) {
    if (columns < 16U) {
      ok = launch.template operator()<1>();
    } else if (columns < 24U) {
      ok = launch.template operator()<2>();
    } else {
      ok = launch.template operator()<4>();
    }
  } else {  // XM8b: 32 output rows a warp past one n-tile only (AffineWideTiles)
    if (columns >= 16U && columns < 24U) {
      ok = launch.template operator()<2>();
    } else if (columns >= 24U) {
      ok = launch.template operator()<4>();
    }
  }
  if (!ok) {
    Args fb = a;
    if (auto st = MaterializePermutedInput<kGlu>(fb, stream); !st) return st;
    return LaunchAffineFallback<kGlu>(fb, stream);
  }
  return Launched(kGlu ? "llmp.decode.vector_glu" : "llmp.decode.vector");
}

// XM8b: a plain product at 32 output rows a warp. The split-K and cluster
// are the 16-row form's own (D-092 row invariance: they fix each column's
// summation order, and a product's rows 5-8 must equal its row 1 bit for
// bit, so the choice never follows the form); where the 32-row form would
// pick another, or cannot hold them, the product runs 16 rows.
template <class T, int kP, bool kOffset>
Status LaunchAffineVectorWide(const Args& a, int sms, Stream stream) {
  const std::uint32_t split = AffineSplitOf<T, 1, kP, false, kOffset>(a, sms);
  if (split != 0U) {
    Args b = a;
    b.vector_split = split;
    b.vector_cluster = AffineClusterOf<T, 1, kP, false, kOffset>(a, split, sms);
    if (AffineSplitOf<T, 2, kP, false, kOffset>(b, sms) == split &&
        AffineClusterOf<T, 2, kP, false, kOffset>(b, split, sms) == b.vector_cluster)
      return LaunchAffineVectorAs<T, 2, kP, false, kOffset>(b, sms, stream);
  }
  return LaunchAffineVectorAs<T, 1, kP, false, kOffset>(a, sms, stream);
}
template <class T, bool kGlu, bool kOffset>
Status LaunchAffineVectorGroups(const Args& a, std::uint32_t groups, int sms, Stream stream) {
  // XM8b: 32 output rows a warp (plain products past one n-tile) where they
  // measured faster (AffineWideRule), or forced.
  bool wide = false;
  if constexpr (!kGlu) {
    wide = a.rows * Element2<T>::kParts > 8U &&
           (a.vector_mtile == 32U ||
            (a.vector_mtile == 0U && AffineWideRule(AffineDeviceOf().arch, sms, groups, kOffset,
                                                    AffineKindOf<kGlu>(a), a.w.k, a.rows)));
  }
  if constexpr (!kGlu) {
    if (wide) {
      return groups == 1U   ? LaunchAffineVectorWide<T, 1, kOffset>(a, sms, stream)
             : groups == 2U ? LaunchAffineVectorWide<T, 2, kOffset>(a, sms, stream)
                            : LaunchAffineVectorWide<T, 4, kOffset>(a, sms, stream);
    }
  }
  return groups == 1U   ? LaunchAffineVectorAs<T, 1, 1, kGlu, kOffset>(a, sms, stream)
         : groups == 2U ? LaunchAffineVectorAs<T, 1, 2, kGlu, kOffset>(a, sms, stream)
                        : LaunchAffineVectorAs<T, 1, 4, kGlu, kOffset>(a, sms, stream);
}

template <class T, bool kGlu>
Status LaunchAffineVectorElement(const Args& a, std::uint32_t groups, bool offset, int sms,
                                 Stream stream) {
  return offset ? LaunchAffineVectorGroups<T, kGlu, true>(a, groups, sms, stream)
                : LaunchAffineVectorGroups<T, kGlu, false>(a, groups, sms, stream);
}

template <bool kGlu>
bool AffineTilesPay(const Args& a, std::uint32_t groups, const AffineDevice& device) {
  return AffineTilesRule(device.arch, device.sms, groups, AffineOffset(a.w), AffineKindOf<kGlu>(a),
                         AffineCodes<kGlu>(a), a.rows, a.vector_path == VectorPath::kAutoRows,
                         a.w.k);
}

// Track 2AU / 2BT: direct-register, SMEM-staged-x, zero-prepare M=1 GEMV for
// 4-bit bias-mode BF16-scale affine weights (MLX group=32 and group=64).
// Eliminates AffinePrepareKernel + 7/8 zero-padded m16n8k16 MMA columns at
// rows == 1, uses exact F32 activations (coherent non-__ldg loads per RE-069),
// LOP3 FP16 nibble unpack (0 I2F), 2-stage register prefetch, PDL, and optional
// register + c residual.
inline constexpr std::uint32_t kAffineM1Warps = 4U;

__device__ __forceinline__ float2 AffineUnpack2F16(std::uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kMagic = Element2<__half>::kMagic;
  const std::uint32_t bits = (v & 0x000F000FU) | kMagic;
  __half2 h;
  __half2 m;
  std::memcpy(&h, &bits, 4);
  std::memcpy(&m, &kMagic, 4);
  return __half22float2(__hsub2(h, m));
#else
  return make_float2(static_cast<float>(v & 15U), static_cast<float>((v >> 16U) & 15U));
#endif
}

__device__ __forceinline__ float AffineM1Dot8(std::uint32_t word, float4 xa, float4 xb) {
  const float2 p0 = AffineUnpack2F16(word);
  const float2 p1 = AffineUnpack2F16(word >> 4U);
  const float2 p2 = AffineUnpack2F16(word >> 8U);
  const float2 p3 = AffineUnpack2F16(word >> 12U);
  float s0 = fmaf(p0.x, xa.x, 0.0f);
  float s1 = fmaf(p0.y, xb.x, 0.0f);
  s0 = fmaf(p1.x, xa.y, s0);
  s1 = fmaf(p1.y, xb.y, s1);
  s0 = fmaf(p2.x, xa.z, s0);
  s1 = fmaf(p2.y, xb.z, s1);
  s0 = fmaf(p3.x, xa.w, s0);
  s1 = fmaf(p3.y, xb.w, s1);
  return s0 + s1;
}

template <bool kGlu, std::uint32_t kOuts>
__global__ void __launch_bounds__(kAffineM1Warps * 32U) AffineBf16OffsetM1Kernel(const Args a) {
  constexpr std::uint32_t kRows = kGlu ? (kOuts * 2U) : kOuts;
  // Double-buffered SMEM staging of 1024 F32 activations per iter (32 chunks x 8 float4,
  // padded to stride 9 float4s = 36 floats/chunk for 0-bank-conflict LDS.128).
  __shared__ float4 x_smem[2][32 * 9];

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((blockIdx.x * kAffineM1Warps) + warp) * kOuts;
  const bool active = (n0 < a.outputs);

  const std::uint8_t* w_ptr[kRows];
  const std::uint16_t* s_ptr[kRows];
  const std::uint16_t* b_ptr[kRows];
  if (active) {
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t out = min(n0 + o, a.outputs - 1U);
        const std::uint32_t rg = a.first + out;
        const std::uint32_t ru = a.first2 + out;
        w_ptr[o * 2U] = a.w.data + (static_cast<std::uint64_t>(rg) * a.w.row_bytes);
        w_ptr[(o * 2U) + 1U] = a.w2.data + (static_cast<std::uint64_t>(ru) * a.w2.row_bytes);
        const std::uint64_t sg = static_cast<std::uint64_t>(rg) * a.w.scale_row_bytes;
        const std::uint64_t su = static_cast<std::uint64_t>(ru) * a.w2.scale_row_bytes;
        s_ptr[o * 2U] = reinterpret_cast<const std::uint16_t*>(a.w.scales + sg);
        s_ptr[(o * 2U) + 1U] = reinterpret_cast<const std::uint16_t*>(a.w2.scales + su);
        b_ptr[o * 2U] = reinterpret_cast<const std::uint16_t*>(a.w.biases + sg);
        b_ptr[(o * 2U) + 1U] = reinterpret_cast<const std::uint16_t*>(a.w2.biases + su);
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t row = a.first + min(n0 + r, a.outputs - 1U);
        w_ptr[r] = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
        const std::uint64_t soff = static_cast<std::uint64_t>(row) * a.w.scale_row_bytes;
        s_ptr[r] = reinterpret_cast<const std::uint16_t*>(a.w.scales + soff);
        b_ptr[r] = reinterpret_cast<const std::uint16_t*>(a.w.biases + soff);
      }
    }
  }

  const std::uint32_t chunks = a.w.k >> 5U;
  const std::uint32_t full_iters = chunks >> 5U;
  const bool grp32 = (a.w.group == 32U);
  const bool sb_al4 = ((a.w.scale_row_bytes & 3U) == 0U) &&
                      ((reinterpret_cast<std::uintptr_t>(a.w.scales) & 3U) == 0U) &&
                      ((reinterpret_cast<std::uintptr_t>(a.w.biases) & 3U) == 0U) &&
                      (!kGlu || (((a.w2.scale_row_bytes & 3U) == 0U) &&
                                 ((reinterpret_cast<std::uintptr_t>(a.w2.scales) & 3U) == 0U) &&
                                 ((reinterpret_cast<std::uintptr_t>(a.w2.biases) & 3U) == 0U)));

  // Coherent loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK (RE-069).
  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], float (&sv)[kRows],
                          float (&bv)[kRows]) {
    const std::uint32_t grp = grp32 ? c : (c >> 1U);
    const std::uint32_t pair = grp >> 1U;
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      wc[r] = *reinterpret_cast<const uint4*>(w_ptr[r] + (static_cast<std::uint64_t>(c) << 4U));
      if (sb_al4) {
        const std::uint32_t sp = reinterpret_cast<const std::uint32_t*>(s_ptr[r])[pair];
        const std::uint32_t bp = reinterpret_cast<const std::uint32_t*>(b_ptr[r])[pair];
        sv[r] = __uint_as_float((grp & 1U) != 0U ? (sp & ~0xFFFFU) : (sp << 16U));
        bv[r] = __uint_as_float((grp & 1U) != 0U ? (bp & ~0xFFFFU) : (bp << 16U));
      } else {
        sv[r] = __uint_as_float(static_cast<std::uint32_t>(s_ptr[r][grp]) << 16U);
        bv[r] = __uint_as_float(static_cast<std::uint32_t>(b_ptr[r][grp]) << 16U);
      }
    }
  };

  // Overlap initial weight L2 prefetch with the preceding kernel's tail via PDL
  // without issuing LDG before ACQBULK (RE-069 / pdl_audit.py).
  if (full_iters > 0U && active && (lane & 7U) == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      asm volatile(
          "prefetch.global.L2 [%0];" ::"l"(w_ptr[r] + (static_cast<std::uint64_t>(lane) << 4U)));
    }
  }
  DecodePdlSync();
  uint4 wc_cur[kRows];
  float sv_cur[kRows];
  float bv_cur[kRows];
  if (full_iters > 0U && active) {
    load_w(lane, wc_cur, sv_cur, bv_cur);
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_chunk, std::uint32_t valid_chunks) {
    const auto* const x_base =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(base_chunk) << 5U));
#pragma unroll
    for (std::uint32_t i = 0U; i < 2U; ++i) {
      const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
      const std::uint32_t ch = idx >> 3U;
      const std::uint32_t vec = idx & 7U;
      if (ch < valid_chunks) {
        x_smem[stage][(ch * 9U) + vec] = x_base[idx];
      }
    }
  };

  const auto compute_chunk = [&](int stage, const uint4(&wc)[kRows], const float (&sv)[kRows],
                                 const float (&bv)[kRows], float (&acc)[kRows]) {
    const float4* const x4 = &x_smem[stage][lane * 9U];
    float sx = 0.0f;
    float qd[kRows];
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) qd[r] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 xa = x4[2 * q];
      const float4 xb = x4[(2 * q) + 1];
      sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        qd[r] += AffineM1Dot8(word, xa, xb);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      acc[r] = fmaf(sv[r], qd[r], fmaf(bv[r], sx, acc[r]));
    }
  };

  float acc[kRows];
#pragma unroll
  for (std::uint32_t r = 0U; r < kRows; ++r) acc[r] = 0.0f;

  if (full_iters > 0U) {
    load_x_stage(0, 0U, 32U);
    __syncthreads();
  }
  for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
    const int cur_stage = static_cast<int>(iter & 1U);
    const int nxt_stage = cur_stage ^ 1;
    uint4 wc_nxt[kRows];
    float sv_nxt[kRows];
    float bv_nxt[kRows];
    if (iter + 1U < full_iters) {
      if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sv_nxt, bv_nxt);
      load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
    }
    if (active) {
      compute_chunk(cur_stage, wc_cur, sv_cur, bv_cur, acc);
    }
    if (iter + 1U < full_iters) {
      __syncthreads();
      if (active) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          wc_cur[r] = wc_nxt[r];
          sv_cur[r] = sv_nxt[r];
          bv_cur[r] = bv_nxt[r];
        }
      }
    }
  }
  if ((chunks & 31U) != 0U) {
    const int tail_stage = static_cast<int>(full_iters & 1U);
    load_x_stage(tail_stage, full_iters << 5U, chunks & 31U);
    __syncthreads();
    const std::uint32_t c = (full_iters << 5U) + lane;
    if (active && c < chunks) {
      load_w(c, wc_cur, sv_cur, bv_cur);
      compute_chunk(tail_stage, wc_cur, sv_cur, bv_cur, acc);
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset);
    }
  }
  if (lane == 0U) {
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t n = n0 + o;
        if (n < a.outputs) {
          const float g = acc[o * 2U] * RowScale(a.w, a.first + n);
          const float u = acc[(o * 2U) + 1U] * RowScale(a.w2, a.first2 + n);
          a.y[n] = Glu(a.glu, g, u, a.limit, a.up_limit);
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t n = n0 + r;
        if (n < a.outputs) {
          float v = acc[r] * RowScale(a.w, a.first + n);
          if (a.c != nullptr) v += a.c[n];
          a.y[n] = v;
        }
      }
    }
  }
}

bool AffineBf16OffsetM1WeightFits4(const Operand& w) {
  return w.bits == 4U && (w.group == 64U || w.group == 32U) &&
         (w.scale_type & kAffineF16Tiles) == 0U && (w.scale_type & kAffineZeroPoint) == 0U &&
         (w.scale_type & kAffineFractionalOffset) == 0U &&
         (w.scale_type & kAffineScaleElement) == 2U && w.biases != nullptr && w.k >= 64U &&
         (w.k % 64U) == 0U && (reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U &&
         (w.row_bytes & 15U) == 0U;
}

bool AffineBf16OffsetM1WeightFits(const Operand& w) {
  if ((w.bits != 4U && w.bits != 5U && w.bits != 6U && w.bits != 8U) ||
      (w.group != 64U && w.group != 32U) || (w.scale_type & kAffineF16Tiles) != 0U ||
      (w.scale_type & kAffineZeroPoint) != 0U || (w.scale_type & kAffineFractionalOffset) != 0U ||
      (w.scale_type & kAffineScaleElement) != 2U || w.biases == nullptr || w.k < 64U ||
      (w.k % 64U) != 0U) {
    return false;
  }
  const std::uintptr_t align_mask = (w.bits == 5U) ? 7U : 15U;
  return (reinterpret_cast<std::uintptr_t>(w.data) & align_mask) == 0U &&
         (w.row_bytes & align_mask) == 0U;
}

bool AffineBf16OffsetM1G64Aligned(const Operand& w) {
  const std::uintptr_t align_mask = (w.bits == 4U) ? 31U : (w.bits == 5U) ? 7U : 15U;
  return w.group == 64U && (reinterpret_cast<std::uintptr_t>(w.data) & align_mask) == 0U &&
         (w.row_bytes & align_mask) == 0U;
}

bool AffineBf16OffsetM1G32Aligned(const Operand& w) {
  const std::uintptr_t align_mask = (w.bits == 4U) ? 31U : (w.bits == 5U) ? 7U : 15U;
  return w.group == 32U && (reinterpret_cast<std::uintptr_t>(w.data) & align_mask) == 0U &&
         (w.row_bytes & align_mask) == 0U &&
         (reinterpret_cast<std::uintptr_t>(w.scales) & 3U) == 0U &&
         (reinterpret_cast<std::uintptr_t>(w.biases) & 3U) == 0U && (w.scale_row_bytes & 3U) == 0U;
}

// Track 2CR / M3.7 W5: 32-byte L1-bypassing, non-L2-evicting load for MLX affine
// weights (1 lane = 64 4-bit weights = 32 B = 1 group of 64 or 2 groups of 32).
// Do NOT use L2::evict_first: MLX affine benefits from L2 warmth across rows and
// projections.
struct alignas(32) AffineVec256 {
  uint4 lo;
  uint4 hi;
};

__device__ __forceinline__ AffineVec256 LoadAffine256NoAlloc(const void* ptr) {
  AffineVec256 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  // Omit .nc so ptxas cannot hoist LDG.E.*.CONSTANT above ACQBULK (RE-069).
  asm volatile(
      "ld.global.L1::no_allocate.L2::256B.v8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(out.lo.x), "=r"(out.lo.y), "=r"(out.lo.z), "=r"(out.lo.w), "=r"(out.hi.x),
        "=r"(out.hi.y), "=r"(out.hi.z), "=r"(out.hi.w)
      : "l"(ptr));
#else
  const auto* p = reinterpret_cast<const uint4*>(ptr);
  out.lo = p[0];
  out.hi = p[1];
#endif
  return out;
}

__device__ __forceinline__ uint4 LoadAffine128NoAlloc(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  // Omit .nc so ptxas cannot hoist LDG.E.*.CONSTANT above ACQBULK (RE-069).
  uint4 out;
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
               : "l"(ptr));
  return out;
#else
  return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint2 LoadAffine64NoAlloc(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  // Omit .nc so ptxas cannot hoist LDG.E.*.CONSTANT above ACQBULK (RE-069).
  uint2 out;
  asm volatile("ld.global.L1::no_allocate.L2::256B.v2.b32 {%0,%1}, [%2];"
               : "=r"(out.x), "=r"(out.y)
               : "l"(ptr));
  return out;
#else
  return *reinterpret_cast<const uint2*>(ptr);
#endif
}

// 64-weight packed code container for kBits in {4, 5, 6, 8} (8 * kBits bytes).
template <int kBits>
struct AffineCodes64 {
  std::uint32_t w[2 * kBits];
};

template <>
struct AffineCodes64<4> {
  AffineVec256 v;
};

template <int kBits>
__device__ __forceinline__ AffineCodes64<kBits> LoadAffineCodes64NoAlloc(const void* ptr) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  AffineCodes64<kBits> out;
  if constexpr (kBits == 4) {
    out.v = LoadAffine256NoAlloc(ptr);
  } else if constexpr (kBits == 5) {
    const auto* const p8 = reinterpret_cast<const uint2*>(ptr);
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const uint2 v = LoadAffine64NoAlloc(p8 + i);
      out.w[2 * i] = v.x;
      out.w[(2 * i) + 1] = v.y;
    }
  } else if constexpr (kBits == 6) {
    const auto* const p16 = reinterpret_cast<const uint4*>(ptr);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const uint4 v = LoadAffine128NoAlloc(p16 + i);
      out.w[4 * i] = v.x;
      out.w[(4 * i) + 1] = v.y;
      out.w[(4 * i) + 2] = v.z;
      out.w[(4 * i) + 3] = v.w;
    }
  } else {
    const auto* const p16 = reinterpret_cast<const uint4*>(ptr);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 v = LoadAffine128NoAlloc(p16 + i);
      out.w[4 * i] = v.x;
      out.w[(4 * i) + 1] = v.y;
      out.w[(4 * i) + 2] = v.z;
      out.w[(4 * i) + 3] = v.w;
    }
  }
  return out;
}

// Exact FP16-magic (1024.0, 10-bit mantissa -> ULP = 1.0, exact for all integers 0..1023)
// pair unpack to FP32: 0 I2F instructions and exact for 4/5/6/8-bit codes (including 128..255).
__device__ __forceinline__ float2 AffineUnpack2F16Pair(std::uint32_t lo, std::uint32_t hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kMagic = Element2<__half>::kMagic;
  const std::uint32_t bits = (lo | (hi << 16U)) | kMagic;
  __half2 h;
  __half2 m;
  std::memcpy(&h, &bits, 4);
  std::memcpy(&m, &kMagic, 4);
  return __half22float2(__hsub2(h, m));
#else
  return make_float2(static_cast<float>(lo), static_cast<float>(hi));
#endif
}

__device__ __forceinline__ float2 AffineUnpack2F16U8(std::uint32_t v) {
  return AffineUnpack2F16Pair(v & 0xFFU, (v >> 16U) & 0xFFU);
}

__device__ __forceinline__ float AffineDot4Codes(std::uint32_t q0, std::uint32_t q1,
                                                 std::uint32_t q2, std::uint32_t q3, float4 x) {
  const float2 p01 = AffineUnpack2F16Pair(q0, q1);
  const float2 p23 = AffineUnpack2F16Pair(q2, q3);
  float s0 = fmaf(p01.x, x.x, 0.0f);
  float s1 = fmaf(p01.y, x.y, 0.0f);
  s0 = fmaf(p23.x, x.z, s0);
  s1 = fmaf(p23.y, x.w, s1);
  return s0 + s1;
}

__device__ __forceinline__ float AffineM1Dot4U8(std::uint32_t word, float4 x) {
  const float2 p02 = AffineUnpack2F16U8(word);
  const float2 p13 = AffineUnpack2F16U8(word >> 8U);
  float s0 = fmaf(p02.x, x.x, 0.0f);
  float s1 = fmaf(p13.x, x.y, 0.0f);
  s0 = fmaf(p02.y, x.z, s0);
  s1 = fmaf(p13.y, x.w, s1);
  return s0 + s1;
}

__device__ __forceinline__ float AffineDot32Bit5(const std::uint32_t* w, const float4* x4) {
  const std::uint32_t w0 = w[0];
  const std::uint32_t w1 = w[1];
  const std::uint32_t w2 = w[2];
  const std::uint32_t w3 = w[3];
  const std::uint32_t w4 = w[4];
  float acc =
      AffineDot4Codes(w0 & 31U, (w0 >> 5U) & 31U, (w0 >> 10U) & 31U, (w0 >> 15U) & 31U, x4[0]);
  acc += AffineDot4Codes((w0 >> 20U) & 31U, (w0 >> 25U) & 31U, ((w0 >> 30U) | (w1 << 2U)) & 31U,
                         (w1 >> 3U) & 31U, x4[1]);
  acc += AffineDot4Codes((w1 >> 8U) & 31U, (w1 >> 13U) & 31U, (w1 >> 18U) & 31U, (w1 >> 23U) & 31U,
                         x4[2]);
  acc += AffineDot4Codes(((w1 >> 28U) | (w2 << 4U)) & 31U, (w2 >> 1U) & 31U, (w2 >> 6U) & 31U,
                         (w2 >> 11U) & 31U, x4[3]);
  acc += AffineDot4Codes((w2 >> 16U) & 31U, (w2 >> 21U) & 31U, (w2 >> 26U) & 31U,
                         ((w2 >> 31U) | (w3 << 1U)) & 31U, x4[4]);
  acc += AffineDot4Codes((w3 >> 4U) & 31U, (w3 >> 9U) & 31U, (w3 >> 14U) & 31U, (w3 >> 19U) & 31U,
                         x4[5]);
  acc += AffineDot4Codes((w3 >> 24U) & 31U, ((w3 >> 29U) | (w4 << 3U)) & 31U, (w4 >> 2U) & 31U,
                         (w4 >> 7U) & 31U, x4[6]);
  acc += AffineDot4Codes((w4 >> 12U) & 31U, (w4 >> 17U) & 31U, (w4 >> 22U) & 31U, (w4 >> 27U) & 31U,
                         x4[7]);
  return acc;
}

__device__ __forceinline__ float AffineDot16Bit6(std::uint32_t w0, std::uint32_t w1,
                                                 std::uint32_t w2, const float4* x4) {
  float acc =
      AffineDot4Codes(w0 & 63U, (w0 >> 6U) & 63U, (w0 >> 12U) & 63U, (w0 >> 18U) & 63U, x4[0]);
  acc += AffineDot4Codes((w0 >> 24U) & 63U, ((w0 >> 30U) | (w1 << 2U)) & 63U, (w1 >> 4U) & 63U,
                         (w1 >> 10U) & 63U, x4[1]);
  acc += AffineDot4Codes((w1 >> 16U) & 63U, (w1 >> 22U) & 63U, ((w1 >> 28U) | (w2 << 4U)) & 63U,
                         (w2 >> 2U) & 63U, x4[2]);
  acc += AffineDot4Codes((w2 >> 8U) & 63U, (w2 >> 14U) & 63U, (w2 >> 20U) & 63U, (w2 >> 26U) & 63U,
                         x4[3]);
  return acc;
}

__device__ __forceinline__ float AffineDot32Bit6(const std::uint32_t* w, const float4* x4) {
  return AffineDot16Bit6(w[0], w[1], w[2], x4) + AffineDot16Bit6(w[3], w[4], w[5], x4 + 4);
}

__device__ __forceinline__ float AffineDot32Bit8(const std::uint32_t* w, const float4* x4) {
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc += AffineM1Dot4U8(w[i], x4[i]);
  }
  return acc;
}

__device__ __forceinline__ float AffineSum32(const float4* x4) {
  float sx = 0.0f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float4 xa = x4[2 * q];
    const float4 xb = x4[(2 * q) + 1];
    sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
  }
  return sx;
}

template <int kBits>
__device__ __forceinline__ float AffineDot32Words(const std::uint32_t* w, const float4* x4) {
  static_assert(kBits == 5 || kBits == 6 || kBits == 8);
  if constexpr (kBits == 5) {
    return AffineDot32Bit5(w, x4);
  } else if constexpr (kBits == 6) {
    return AffineDot32Bit6(w, x4);
  } else {
    return AffineDot32Bit8(w, x4);
  }
}

template <int kBits>
__device__ __forceinline__ float AffineDot32Half(const AffineCodes64<kBits>& c, int half,
                                                 const float4* x4) {
  static_assert(kBits == 5 || kBits == 6 || kBits == 8);
  return AffineDot32Words<kBits>(&c.w[half * kBits], x4);
}

template <bool kGrp32>
struct AffineM1Sb;

template <>
struct AffineM1Sb<false> {
  std::uint32_t sb;  // low 16: BF16 scale, high 16: BF16 bias
};

template <>
struct AffineM1Sb<true> {
  std::uint32_t s;  // 2 packed BF16 scales
  std::uint32_t b;  // 2 packed BF16 biases
};

template <bool kGlu, bool kGrp32, std::uint32_t kOuts, int kBits = 4>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, 4)
    AffineBf16OffsetM1Vec256Kernel(const Args a) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  constexpr std::uint32_t kRows = kGlu ? (kOuts * 2U) : kOuts;
  constexpr std::uint64_t kStepBytes = static_cast<std::uint64_t>(8U * kBits);
  using Codes = AffineCodes64<kBits>;
  using Sb = AffineM1Sb<kGrp32>;
  // Double-buffered SMEM staging of 2048 F32 activations per iter (32 x 64-weight blocks,
  // padded by +1 float4 = 68 floats/block for 0-bank-conflict LDS.128).
  __shared__ float4 x_smem[2][32][16 + 1];

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((blockIdx.x * kAffineM1Warps) + warp) * kOuts;
  const bool active = (n0 < a.outputs);
  const std::uint32_t max_o = active ? (a.outputs - 1U - n0) : 0U;

  // Compact base pointers (3 for plain, 6 for GLU) to keep REG <= 128 -> 4 CTAs/SM on GB10.
  const std::uint32_t base_r0 = active ? (a.first + n0) : 0U;
  const std::uint8_t* const w0_base =
      a.w.data + (static_cast<std::uint64_t>(base_r0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint32_t base_r1 = (kGlu && active) ? (a.first2 + n0) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(base_r1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;

  const std::uint32_t groups = a.w.k >> 6U;
  const std::uint32_t full_iters = groups >> 5U;
  const std::uint32_t tail = groups & 31U;

  // Coherent scale/bias loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK
  // (RE-069).
  const auto load_w = [&](std::uint32_t g, Codes(&wc)[kRows], Sb(&sb)[kRows]) {
    const std::uint64_t w_goff = static_cast<std::uint64_t>(g) * kStepBytes;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        const std::uint64_t woff0 = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_goff;
        const std::uint64_t woff1 = (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_goff;
        const std::uint64_t soff0 = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        const std::uint64_t soff1 = static_cast<std::uint64_t>(ro) * a.w2.scale_row_bytes;
        wc[o * 2U] = LoadAffineCodes64NoAlloc<kBits>(w0_base + woff0);
        wc[(o * 2U) + 1U] = LoadAffineCodes64NoAlloc<kBits>(w1_base + woff1);
        if constexpr (kGrp32) {
          sb[o * 2U].s = reinterpret_cast<const std::uint32_t*>(s0_base + soff0)[g];
          sb[o * 2U].b = reinterpret_cast<const std::uint32_t*>(b0_base + soff0)[g];
          sb[(o * 2U) + 1U].s = reinterpret_cast<const std::uint32_t*>(s1_base + soff1)[g];
          sb[(o * 2U) + 1U].b = reinterpret_cast<const std::uint32_t*>(b1_base + soff1)[g];
        } else {
          const std::uint32_t sg = reinterpret_cast<const std::uint16_t*>(s0_base + soff0)[g];
          const std::uint32_t bg = reinterpret_cast<const std::uint16_t*>(b0_base + soff0)[g];
          const std::uint32_t su = reinterpret_cast<const std::uint16_t*>(s1_base + soff1)[g];
          const std::uint32_t bu = reinterpret_cast<const std::uint16_t*>(b1_base + soff1)[g];
          sb[o * 2U].sb = sg | (bg << 16U);
          sb[(o * 2U) + 1U].sb = su | (bu << 16U);
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_goff;
        const std::uint64_t soff = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        wc[r] = LoadAffineCodes64NoAlloc<kBits>(w0_base + woff);
        if constexpr (kGrp32) {
          sb[r].s = reinterpret_cast<const std::uint32_t*>(s0_base + soff)[g];
          sb[r].b = reinterpret_cast<const std::uint32_t*>(b0_base + soff)[g];
        } else {
          const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s0_base + soff)[g];
          const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b0_base + soff)[g];
          sb[r].sb = sv | (bv << 16U);
        }
      }
    }
  };

  // Overlap initial weight L2 prefetch with the preceding kernel's tail via PDL
  // without issuing LDG before ACQBULK (RE-069 / pdl_audit.py).
  if (active && (full_iters > 0U || lane < tail) && (lane & 3U) == 0U) {
    const std::uint64_t w_goff = static_cast<std::uint64_t>(lane) * kStepBytes;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_goff));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w1_base + (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_goff));
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_goff));
      }
    }
  }
  DecodePdlSync();
  Codes wc_cur[kRows];
  Sb sb_cur[kRows];
  if (full_iters > 0U) {
    if (active) load_w(lane, wc_cur, sb_cur);
  } else if (active && lane < tail) {
    load_w(lane, wc_cur, sb_cur);
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_grp, std::uint32_t valid_grps) {
    const auto* const x_base =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(base_grp) << 6U));
#pragma unroll
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
      const std::uint32_t grp = idx >> 4U;
      const std::uint32_t vec = idx & 15U;
      if (grp < valid_grps) {
        x_smem[stage][grp][vec] = x_base[idx];
      }
    }
  };

  const auto compute_chunk = [&](int stage, const Codes(&wc)[kRows], const Sb(&sb)[kRows],
                                 float (&acc)[kRows]) {
    const float4* const x4 = x_smem[stage][lane];
    float sx0 = 0.0f;
    float qd0[kRows];
    if constexpr (kBits == 4) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd0[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
        sx0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].v.lo.x
                                     : (q == 1) ? wc[r].v.lo.y
                                     : (q == 2) ? wc[r].v.lo.z
                                                : wc[r].v.lo.w;
          qd0[r] += AffineM1Dot8(word, xa, xb);
        }
      }
    } else {
      sx0 = AffineSum32(x4);
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        qd0[r] = AffineDot32Half<kBits>(wc[r], 0, x4);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      float sv;
      float bv;
      if constexpr (kGrp32) {
        sv = __uint_as_float(sb[r].s << 16U);
        bv = __uint_as_float(sb[r].b << 16U);
      } else {
        sv = __uint_as_float(sb[r].sb << 16U);
        bv = __uint_as_float(sb[r].sb & ~0xFFFFU);
      }
      acc[r] = fmaf(sv, qd0[r], fmaf(bv, sx0, acc[r]));
    }
    float sx1 = 0.0f;
    float qd1[kRows];
    if constexpr (kBits == 4) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd1[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[8 + (2 * q)];
        const float4 xb = x4[8 + (2 * q) + 1];
        sx1 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].v.hi.x
                                     : (q == 1) ? wc[r].v.hi.y
                                     : (q == 2) ? wc[r].v.hi.z
                                                : wc[r].v.hi.w;
          qd1[r] += AffineM1Dot8(word, xa, xb);
        }
      }
    } else {
      sx1 = AffineSum32(x4 + 8);
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        qd1[r] = AffineDot32Half<kBits>(wc[r], 1, x4 + 8);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      float sv;
      float bv;
      if constexpr (kGrp32) {
        sv = __uint_as_float(sb[r].s & ~0xFFFFU);
        bv = __uint_as_float(sb[r].b & ~0xFFFFU);
      } else {
        sv = __uint_as_float(sb[r].sb << 16U);
        bv = __uint_as_float(sb[r].sb & ~0xFFFFU);
      }
      acc[r] = fmaf(sv, qd1[r], fmaf(bv, sx1, acc[r]));
    }
  };

  float acc[kRows];
#pragma unroll
  for (std::uint32_t r = 0U; r < kRows; ++r) acc[r] = 0.0f;

  if (full_iters == 0U) {
    load_x_stage(0, 0U, tail);
    __syncthreads();
    if (active && lane < tail) {
      compute_chunk(0, wc_cur, sb_cur, acc);
    }
  } else {
    load_x_stage(0, 0U, 32U);
    __syncthreads();
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      const int cur_stage = static_cast<int>(iter & 1U);
      const int nxt_stage = cur_stage ^ 1;
      Codes wc_nxt[kRows];
      Sb sb_nxt[kRows];
      if (iter + 1U < full_iters) {
        if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sb_nxt);
        load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
      } else if (tail != 0U) {
        if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_nxt, sb_nxt);
        load_x_stage(nxt_stage, full_iters << 5U, tail);
      }
      if (active) {
        compute_chunk(cur_stage, wc_cur, sb_cur, acc);
      }
      if (iter + 1U < full_iters) {
        __syncthreads();
        if (active) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kRows; ++r) {
            wc_cur[r] = wc_nxt[r];
            sb_cur[r] = sb_nxt[r];
          }
        }
      } else if (tail != 0U) {
        __syncthreads();
        if (active && lane < tail) {
          compute_chunk(nxt_stage, wc_nxt, sb_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset);
    }
  }
  if (lane == 0U) {
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t n = n0 + o;
        if (n < a.outputs) {
          const float g = acc[o * 2U] * RowScale(a.w, a.first + n);
          const float u = acc[(o * 2U) + 1U] * RowScale(a.w2, a.first2 + n);
          a.y[n] = Glu(a.glu, g, u, a.limit, a.up_limit);
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t n = n0 + r;
        if (n < a.outputs) {
          float v = acc[r] * RowScale(a.w, a.first + n);
          if (a.c != nullptr) v += a.c[n];
          a.y[n] = v;
        }
      }
    }
  }
}

__device__ __forceinline__ uint4 LoadAffine128Stream(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return *reinterpret_cast<const uint4*>(ptr);
#endif
}

// Direct-register, SMEM-staged exact-F32, 100%-coalesced streaming uint4
// (16 B/lane = 32 weights/lane, 512 B/warp = 4 consecutive cache lines)
// GEMV/small-M (M=1..4) for MLX BF16-offset 4-bit affine weights (g32/g64)
// on Ampere (sm_80..sm_89). Bit-exact D-092 row-invariant across M=1..4.
template <std::uint32_t kM, bool kGlu, std::uint32_t kOuts>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, (kM <= 2U) ? 4 : 3)
    AffineBf16OffsetSm86Vec128Kernel(const Args a) {
  constexpr std::uint32_t kRows = kGlu ? (kOuts * 2U) : kOuts;
  constexpr std::uint32_t kStages = (kM <= 2U) ? 2U : 1U;
  __shared__ float4 x_smem[kStages][kM][32 * 9];

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((blockIdx.x * kAffineM1Warps) + warp) * kOuts;
  const bool active = (n0 < a.outputs);
  const std::uint32_t max_o = active ? (a.outputs - 1U - n0) : 0U;

  const std::uint32_t base_r0 = active ? (a.first + n0) : 0U;
  const std::uint8_t* const w0_base =
      a.w.data + (static_cast<std::uint64_t>(base_r0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint32_t base_r1 = (kGlu && active) ? (a.first2 + n0) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(base_r1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;

  const std::uint32_t grp_shift = (a.w.group == 64U) ? 1U : 0U;
  const std::uint32_t chunks = a.w.k >> 5U;
  const std::uint32_t full_iters = chunks >> 5U;
  const std::uint32_t tail = chunks & 31U;

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], std::uint32_t (&sb)[kRows]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t grp = c >> grp_shift;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        const std::uint64_t woff0 = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff;
        const std::uint64_t woff1 = (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_coff;
        const std::uint64_t soff0 = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        const std::uint64_t soff1 = static_cast<std::uint64_t>(ro) * a.w2.scale_row_bytes;
        wc[o * 2U] = LoadAffine128Stream(w0_base + woff0);
        wc[(o * 2U) + 1U] = LoadAffine128Stream(w1_base + woff1);
        const std::uint32_t sg = reinterpret_cast<const std::uint16_t*>(s0_base + soff0)[grp];
        const std::uint32_t bg = reinterpret_cast<const std::uint16_t*>(b0_base + soff0)[grp];
        const std::uint32_t su = reinterpret_cast<const std::uint16_t*>(s1_base + soff1)[grp];
        const std::uint32_t bu = reinterpret_cast<const std::uint16_t*>(b1_base + soff1)[grp];
        sb[o * 2U] = sg | (bg << 16U);
        sb[(o * 2U) + 1U] = su | (bu << 16U);
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff;
        const std::uint64_t soff = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        wc[r] = LoadAffine128Stream(w0_base + woff);
        const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s0_base + soff)[grp];
        const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b0_base + soff)[grp];
        sb[r] = sv | (bv << 16U);
      }
    }
  };

  DecodePdlSync();
  uint4 wc_cur[kRows];
  std::uint32_t sb_cur[kRows];
  if constexpr (kStages == 2U) {
    if (full_iters > 0U) {
      if (active) load_w(lane, wc_cur, sb_cur);
    } else if (active && lane < tail) {
      load_w(lane, wc_cur, sb_cur);
    }
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_chunk, std::uint32_t valid_chunks) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      const auto* const x_base =
          reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                          (static_cast<std::uint64_t>(base_chunk) << 5U));
#pragma unroll
      for (std::uint32_t i = 0U; i < 2U; ++i) {
        const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
        const std::uint32_t ch = idx >> 3U;
        const std::uint32_t vec = idx & 7U;
        if (ch < valid_chunks) {
          x_smem[stage][m][(ch * 9U) + vec] = x_base[idx];
        }
      }
    }
  };

  const auto compute_chunk = [&](int stage, const uint4(&wc)[kRows],
                                 const std::uint32_t (&sb)[kRows], float (&acc)[kM][kRows]) {
    float sx[kM];
    float qd[kM][kRows];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      sx[m] = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd[m][r] = 0.0f;
    }
    if constexpr (kM == 1U) {
      const float4* const x4 = &x_smem[stage][0][lane * 9U];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
        sx[0] += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          qd[0][r] += AffineM1Dot8(word, xa, xb);
        }
      }
    } else {
      // Unpack each weight word ONCE and reuse across all kM tokens.
#pragma unroll
      for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          const float2 p0 = AffineUnpack2F16(word);
          const float2 p1 = AffineUnpack2F16(word >> 4U);
          const float2 p2 = AffineUnpack2F16(word >> 8U);
          const float2 p3 = AffineUnpack2F16(word >> 12U);
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            const float4* const x4 = &x_smem[stage][m][lane * 9U];
            const float4 xa = x4[2 * q];
            const float4 xb = x4[(2 * q) + 1];
            if (r == 0U) {
              sx[m] += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
            }
            float s0 = fmaf(p0.x, xa.x, 0.0f);
            float s1 = fmaf(p0.y, xb.x, 0.0f);
            s0 = fmaf(p1.x, xa.y, s0);
            s1 = fmaf(p1.y, xb.y, s1);
            s0 = fmaf(p2.x, xa.z, s0);
            s1 = fmaf(p2.y, xb.z, s1);
            s0 = fmaf(p3.x, xa.w, s0);
            s1 = fmaf(p3.y, xb.w, s1);
            qd[m][r] += s0 + s1;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        acc[m][r] = fmaf(sv, qd[m][r], fmaf(bv, sx[m], acc[m][r]));
      }
    }
  };

  float acc[kM][kRows];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) acc[m][r] = 0.0f;
  }

  if constexpr (kStages == 2U) {
    if (full_iters == 0U) {
      load_x_stage(0, 0U, tail);
      __syncthreads();
      if (active && lane < tail) {
        compute_chunk(0, wc_cur, sb_cur, acc);
      }
    } else {
      load_x_stage(0, 0U, 32U);
      __syncthreads();
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const int cur_stage = static_cast<int>(iter & 1U);
        const int nxt_stage = cur_stage ^ 1;
        uint4 wc_nxt[kRows];
        std::uint32_t sb_nxt[kRows];
        if (iter + 1U < full_iters) {
          if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sb_nxt);
          load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
        } else if (tail != 0U) {
          if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_nxt, sb_nxt);
          load_x_stage(nxt_stage, full_iters << 5U, tail);
        }
        if (active) {
          compute_chunk(cur_stage, wc_cur, sb_cur, acc);
        }
        if (iter + 1U < full_iters) {
          __syncthreads();
          if (active) {
#pragma unroll
            for (std::uint32_t r = 0U; r < kRows; ++r) {
              wc_cur[r] = wc_nxt[r];
              sb_cur[r] = sb_nxt[r];
            }
          }
        } else if (tail != 0U) {
          __syncthreads();
          if (active && lane < tail) {
            compute_chunk(nxt_stage, wc_nxt, sb_nxt, acc);
          }
        }
      }
    }
  } else {
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      if (active) load_w((iter << 5U) + lane, wc_cur, sb_cur);
      load_x_stage(0, iter << 5U, 32U);
      __syncthreads();
      if (active) {
        compute_chunk(0, wc_cur, sb_cur, acc);
      }
      if (iter + 1U < full_iters || tail != 0U) {
        __syncthreads();
      }
    }
    if (tail != 0U) {
      if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_cur, sb_cur);
      load_x_stage(0, full_iters << 5U, tail);
      __syncthreads();
      if (active && lane < tail) {
        compute_chunk(0, wc_cur, sb_cur, acc);
      }
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        acc[m][r] += __shfl_down_sync(0xFFFFFFFFU, acc[m][r], offset);
      }
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      const std::uint64_t y_row = static_cast<std::uint64_t>(m) * a.y_stride;
      if constexpr (kGlu) {
#pragma unroll
        for (std::uint32_t o = 0U; o < kOuts; ++o) {
          const std::uint32_t n = n0 + o;
          if (n < a.outputs) {
            const float g = acc[m][o * 2U] * RowScale(a.w, a.first + n);
            const float u = acc[m][(o * 2U) + 1U] * RowScale(a.w2, a.first2 + n);
            a.y[y_row + n] = Glu(a.glu, g, u, a.limit, a.up_limit);
          }
        }
      } else {
        const std::uint64_t c_row = static_cast<std::uint64_t>(m) * a.c_stride;
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t n = n0 + r;
          if (n < a.outputs) {
            float v = acc[m][r] * RowScale(a.w, a.first + n);
            if (a.c != nullptr) v += a.c[c_row + n];
            if (a.relu2) v = v > 0.0f ? v * v : 0.0f;
            a.y[y_row + n] = v;
          }
        }
      }
    }
  }
}

template <std::uint32_t kM, std::uint32_t kOuts>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, (kM <= 2U) ? 4 : 3)
    AffineBf16OffsetSm86Vec128MultiKernel(const MultiArgs a) {
  constexpr std::uint32_t kTileOut = kAffineM1Warps * kOuts;
  constexpr std::uint32_t kStages = (kM <= 2U) ? 2U : 1U;
  __shared__ float4 x_smem[kStages][kM][32 * 9];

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
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (warp * kOuts);
  const bool active = (n0 < outputs);
  const std::uint32_t max_o = active ? (outputs - 1U - n0) : 0U;

  const std::uint32_t base_r0 = active ? (first + n0) : 0U;
  const std::uint8_t* const w0_base = p.data + (static_cast<std::uint64_t>(base_r0) * p.row_bytes);
  const std::uint8_t* const s0_base =
      p.scales + (static_cast<std::uint64_t>(base_r0) * p.scale_row_bytes);
  const std::uint8_t* const b0_base =
      p.biases + (static_cast<std::uint64_t>(base_r0) * p.scale_row_bytes);

  const std::uint32_t grp_shift = (p.group == 64U) ? 1U : 0U;
  const std::uint32_t chunks = p.k >> 5U;
  const std::uint32_t full_iters = chunks >> 5U;
  const std::uint32_t tail = chunks & 31U;

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kOuts], std::uint32_t (&sb)[kOuts]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t grp = c >> grp_shift;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_coff;
      const std::uint64_t soff = static_cast<std::uint64_t>(ro) * p.scale_row_bytes;
      wc[r] = LoadAffine128Stream(w0_base + woff);
      const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s0_base + soff)[grp];
      const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b0_base + soff)[grp];
      sb[r] = sv | (bv << 16U);
    }
  };

  DecodePdlSync();
  uint4 wc_cur[kOuts];
  std::uint32_t sb_cur[kOuts];
  if constexpr (kStages == 2U) {
    if (full_iters > 0U) {
      if (active) load_w(lane, wc_cur, sb_cur);
    } else if (active && lane < tail) {
      load_w(lane, wc_cur, sb_cur);
    }
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_chunk, std::uint32_t valid_chunks) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      const auto* const x_base =
          reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                          (static_cast<std::uint64_t>(base_chunk) << 5U));
#pragma unroll
      for (std::uint32_t i = 0U; i < 2U; ++i) {
        const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
        const std::uint32_t ch = idx >> 3U;
        const std::uint32_t vec = idx & 7U;
        if (ch < valid_chunks) {
          x_smem[stage][m][(ch * 9U) + vec] = x_base[idx];
        }
      }
    }
  };

  const auto compute_chunk = [&](int stage, const uint4(&wc)[kOuts],
                                 const std::uint32_t (&sb)[kOuts], float (&acc)[kM][kOuts]) {
    float sx[kM];
    float qd[kM][kOuts];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      sx[m] = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) qd[m][r] = 0.0f;
    }
    if constexpr (kM == 1U) {
      const float4* const x4 = &x_smem[stage][0][lane * 9U];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
        sx[0] += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          qd[0][r] += AffineM1Dot8(word, xa, xb);
        }
      }
    } else {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          const float2 p0 = AffineUnpack2F16(word);
          const float2 p1 = AffineUnpack2F16(word >> 4U);
          const float2 p2 = AffineUnpack2F16(word >> 8U);
          const float2 p3 = AffineUnpack2F16(word >> 12U);
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            const float4* const x4 = &x_smem[stage][m][lane * 9U];
            const float4 xa = x4[2 * q];
            const float4 xb = x4[(2 * q) + 1];
            if (r == 0U) {
              sx[m] += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
            }
            float s0 = fmaf(p0.x, xa.x, 0.0f);
            float s1 = fmaf(p0.y, xb.x, 0.0f);
            s0 = fmaf(p1.x, xa.y, s0);
            s1 = fmaf(p1.y, xb.y, s1);
            s0 = fmaf(p2.x, xa.z, s0);
            s1 = fmaf(p2.y, xb.z, s1);
            s0 = fmaf(p3.x, xa.w, s0);
            s1 = fmaf(p3.y, xb.w, s1);
            qd[m][r] += s0 + s1;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        acc[m][r] = fmaf(sv, qd[m][r], fmaf(bv, sx[m], acc[m][r]));
      }
    }
  };

  float acc[kM][kOuts];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) acc[m][r] = 0.0f;
  }

  if constexpr (kStages == 2U) {
    if (full_iters == 0U) {
      load_x_stage(0, 0U, tail);
      __syncthreads();
      if (active && lane < tail) {
        compute_chunk(0, wc_cur, sb_cur, acc);
      }
    } else {
      load_x_stage(0, 0U, 32U);
      __syncthreads();
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const int cur_stage = static_cast<int>(iter & 1U);
        const int nxt_stage = cur_stage ^ 1;
        uint4 wc_nxt[kOuts];
        std::uint32_t sb_nxt[kOuts];
        if (iter + 1U < full_iters) {
          if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sb_nxt);
          load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
        } else if (tail != 0U) {
          if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_nxt, sb_nxt);
          load_x_stage(nxt_stage, full_iters << 5U, tail);
        }
        if (active) {
          compute_chunk(cur_stage, wc_cur, sb_cur, acc);
        }
        if (iter + 1U < full_iters) {
          __syncthreads();
          if (active) {
#pragma unroll
            for (std::uint32_t r = 0U; r < kOuts; ++r) {
              wc_cur[r] = wc_nxt[r];
              sb_cur[r] = sb_nxt[r];
            }
          }
        } else if (tail != 0U) {
          __syncthreads();
          if (active && lane < tail) {
            compute_chunk(nxt_stage, wc_nxt, sb_nxt, acc);
          }
        }
      }
    }
  } else {
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      if (active) load_w((iter << 5U) + lane, wc_cur, sb_cur);
      load_x_stage(0, iter << 5U, 32U);
      __syncthreads();
      if (active) {
        compute_chunk(0, wc_cur, sb_cur, acc);
      }
      if (iter + 1U < full_iters || tail != 0U) {
        __syncthreads();
      }
    }
    if (tail != 0U) {
      if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_cur, sb_cur);
      load_x_stage(0, full_iters << 5U, tail);
      __syncthreads();
      if (active && lane < tail) {
        compute_chunk(0, wc_cur, sb_cur, acc);
      }
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        acc[m][r] += __shfl_down_sync(0xFFFFFFFFU, acc[m][r], offset);
      }
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      const std::uint64_t y_row = static_cast<std::uint64_t>(m) * y_stride;
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        const std::uint32_t n = n0 + r;
        if (n < outputs) {
          y_base[y_row + n] = acc[m][r] * RowScale(p, first + n);
        }
      }
    }
  }
}

// Zero-SMEM, zero-__syncthreads() streaming warp GEMV for 8-bit MLX BF16-offset
// affine weights (group=32 or 64, M=1). Each lane loads 16 contiguous 8-bit
// weights (uint4 = 16 B, 100% coalesced L1-bypassing LDG.128) which always lie
// within a single group (16 <= 32 <= 64). Activations x are read directly from
// L1 cache (4-32 KiB, 100% L1-hot across all warps). kLanesPerRow=16 covers
// short K < 512 (e.g. K=256 at 100% warp lane utilization), and kLanesPerRow=32
// covers K >= 512 (K=512..8192 at 100% warp lane utilization) with 2-stage
// software pipelining for high in-flight LDG MLP and low register pressure.
template <bool kGlu, bool kGrp32, std::uint32_t kOuts, std::uint32_t kLanesPerRow>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, 4)
    AffineBf16OffsetM1Bit8StreamKernel(const Args a) {
  static_assert(kLanesPerRow == 16U || kLanesPerRow == 32U);
  constexpr std::uint32_t kRows = kGlu ? (kOuts * 2U) : kOuts;
  constexpr std::uint32_t kSubWarpsPerCta = (kAffineM1Warps * 32U) / kLanesPerRow;
  constexpr std::uint32_t kGrpChunkShift = kGrp32 ? 1U : 2U;

  const std::uint32_t sub_warp = threadIdx.x / kLanesPerRow;
  const std::uint32_t sub_lane = threadIdx.x & (kLanesPerRow - 1U);
  const std::uint32_t n0 = ((blockIdx.x * kSubWarpsPerCta) + sub_warp) * kOuts;
  const bool active = (n0 < a.outputs);
  const std::uint32_t max_o = active ? (a.outputs - 1U - n0) : 0U;

  const std::uint32_t base_r0 = active ? (a.first + n0) : 0U;
  const std::uint8_t* const w0_base =
      a.w.data + (static_cast<std::uint64_t>(base_r0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint32_t base_r1 = (kGlu && active) ? (a.first2 + n0) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(base_r1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;

  const std::uint32_t chunks = a.w.k >> 4U;
  const std::uint32_t full_iters = chunks / kLanesPerRow;
  const std::uint32_t tail = chunks & (kLanesPerRow - 1U);

  // Coherent scale/bias loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK
  // (RE-069).
  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], std::uint32_t (&sb)[kRows]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t g = c >> kGrpChunkShift;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        const std::uint64_t woff0 = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff;
        const std::uint64_t woff1 = (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_coff;
        const std::uint64_t soff0 = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        const std::uint64_t soff1 = static_cast<std::uint64_t>(ro) * a.w2.scale_row_bytes;
        wc[o * 2U] = LoadAffine128NoAlloc(w0_base + woff0);
        wc[(o * 2U) + 1U] = LoadAffine128NoAlloc(w1_base + woff1);
        const std::uint32_t sg = reinterpret_cast<const std::uint16_t*>(s0_base + soff0)[g];
        const std::uint32_t bg = reinterpret_cast<const std::uint16_t*>(b0_base + soff0)[g];
        const std::uint32_t su = reinterpret_cast<const std::uint16_t*>(s1_base + soff1)[g];
        const std::uint32_t bu = reinterpret_cast<const std::uint16_t*>(b1_base + soff1)[g];
        sb[o * 2U] = sg | (bg << 16U);
        sb[(o * 2U) + 1U] = su | (bu << 16U);
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff;
        const std::uint64_t soff = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        wc[r] = LoadAffine128NoAlloc(w0_base + woff);
        const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s0_base + soff)[g];
        const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b0_base + soff)[g];
        sb[r] = sv | (bv << 16U);
      }
    }
  };

  const auto compute_step = [&](std::uint32_t c, const uint4(&wc)[kRows],
                                const std::uint32_t (&sb)[kRows], float (&acc)[kRows]) {
    const auto* const x4 =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(c) << 4U));
    float sx = 0.0f;
    float qd[kRows];
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) qd[r] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 xv = x4[q];
      sx += (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        qd[r] += AffineM1Dot4U8(word, xv);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
      acc[r] = fmaf(sv, qd[r], fmaf(bv, sx, acc[r]));
    }
  };

  // Overlap initial weight L2 prefetch with the preceding kernel's tail via PDL.
  if (active && (full_iters > 0U || sub_lane < tail) && (sub_lane & 7U) == 0U) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(sub_lane) << 4U;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w1_base + (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_coff));
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff));
      }
    }
  }
  DecodePdlSync();

  float acc[kRows];
#pragma unroll
  for (std::uint32_t r = 0U; r < kRows; ++r) acc[r] = 0.0f;

  if (active) {
    if constexpr (kRows >= 4U) {
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc[kRows];
        std::uint32_t sb[kRows];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
      if (tail != 0U && sub_lane < tail) {
        const std::uint32_t cur_c = (full_iters * kLanesPerRow) + sub_lane;
        uint4 wc[kRows];
        std::uint32_t sb[kRows];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
    } else if (full_iters == 0U) {
      if (sub_lane < tail) {
        uint4 wc[kRows];
        std::uint32_t sb[kRows];
        load_w(sub_lane, wc, sb);
        compute_step(sub_lane, wc, sb, acc);
      }
    } else {
      uint4 wc_cur[kRows];
      std::uint32_t sb_cur[kRows];
      load_w(sub_lane, wc_cur, sb_cur);
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc_nxt[kRows];
        std::uint32_t sb_nxt[kRows];
        if (iter + 1U < full_iters) {
          load_w(((iter + 1U) * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        } else if (tail != 0U && sub_lane < tail) {
          load_w((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        }
        compute_step(cur_c, wc_cur, sb_cur, acc);
        if (iter + 1U < full_iters) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kRows; ++r) {
            wc_cur[r] = wc_nxt[r];
            sb_cur[r] = sb_nxt[r];
          }
        } else if (tail != 0U && sub_lane < tail) {
          compute_step((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

  // Execute shuffle across all 32 lanes unconditionally so half-warps stay convergent.
#pragma unroll
  for (int offset = static_cast<int>(kLanesPerRow / 2U); offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset, static_cast<int>(kLanesPerRow));
    }
  }
  if (active && sub_lane == 0U) {
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t n = n0 + o;
        if (n < a.outputs) {
          const float g = acc[o * 2U] * RowScale(a.w, a.first + n);
          const float u = acc[(o * 2U) + 1U] * RowScale(a.w2, a.first2 + n);
          a.y[n] = Glu(a.glu, g, u, a.limit, a.up_limit);
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t n = n0 + r;
        if (n < a.outputs) {
          float v = acc[r] * RowScale(a.w, a.first + n);
          if (a.c != nullptr) v += a.c[n];
          a.y[n] = v;
        }
      }
    }
  }
}

// Zero-memset, zero-atomic, full-PDL intra-CTA Warp-K-Reduce GEMV for small-
// and medium-N 8-bit MLX BF16-offset affine projections (e.g. N=1, 4, 32, 256
// plain and N=512 GLU with K >= 1024). One CTA owns one output row (grid.x = N)
// and partitions K in 512-weight steps across kWarps warps, reducing the kWarps
// partial sums in 16-32 bytes of SMEM with deterministic warp order and full
// PDL overlap (no cudaMemsetAsync or atomicAdd).
template <bool kGlu, bool kGrp32, std::uint32_t kWarps>
__global__ void __launch_bounds__(kWarps * 32U, kWarps == 8U ? 2 : 4)
    AffineBf16OffsetM1Bit8WarpKReduceKernel(const Args a) {
  static_assert(kWarps == 4U || kWarps == 8U);
  constexpr std::uint32_t kGrpChunkShift = kGrp32 ? 1U : 2U;
  constexpr std::uint32_t kRows = kGlu ? 2U : 1U;
  __shared__ float warp_sums[kRows][kWarps];

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n = blockIdx.x;
  if (n >= a.outputs) return;

  const std::uint32_t total_chunks = a.w.k >> 4U;
  const std::uint32_t total_steps = total_chunks >> 5U;
  const std::uint32_t tail = total_chunks & 31U;
  const std::uint32_t step_begin = (warp * total_steps) / kWarps;
  const std::uint32_t step_end = ((warp + 1U) * total_steps) / kWarps;
  const bool do_tail = (warp + 1U == kWarps) && (tail != 0U);

  const std::uint32_t row0 = a.first + n;
  const std::uint8_t* const w0_base = a.w.data + (static_cast<std::uint64_t>(row0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(row0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(row0) * a.w.scale_row_bytes);
  const std::uint32_t row1 = kGlu ? (a.first2 + n) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(row1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(row1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(row1) * a.w2.scale_row_bytes)) : nullptr;

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], std::uint32_t (&sb)[kRows]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t g = c >> kGrpChunkShift;
    wc[0] = LoadAffine128NoAlloc(w0_base + w_coff);
    const std::uint32_t sv0 = reinterpret_cast<const std::uint16_t*>(s0_base)[g];
    const std::uint32_t bv0 = reinterpret_cast<const std::uint16_t*>(b0_base)[g];
    sb[0] = sv0 | (bv0 << 16U);
    if constexpr (kGlu) {
      wc[1] = LoadAffine128NoAlloc(w1_base + w_coff);
      const std::uint32_t sv1 = reinterpret_cast<const std::uint16_t*>(s1_base)[g];
      const std::uint32_t bv1 = reinterpret_cast<const std::uint16_t*>(b1_base)[g];
      sb[1] = sv1 | (bv1 << 16U);
    }
  };

  const auto compute_step = [&](std::uint32_t c, const uint4(&wc)[kRows],
                                const std::uint32_t (&sb)[kRows], float (&acc)[kRows]) {
    const auto* const x4 =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(c) << 4U));
    float sx = 0.0f;
    float qd[kRows];
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) qd[r] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 xv = x4[q];
      sx += (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        qd[r] += AffineM1Dot4U8(word, xv);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
      acc[r] = fmaf(sv, qd[r], fmaf(bv, sx, acc[r]));
    }
  };

  if (step_begin < step_end && (lane & 7U) == 0U) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>((step_begin << 5U) + lane) << 4U;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(w0_base + w_coff));
    if constexpr (kGlu) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w1_base + w_coff));
    }
  }
  DecodePdlSync();

  float acc[kRows];
#pragma unroll
  for (std::uint32_t r = 0U; r < kRows; ++r) acc[r] = 0.0f;

  if (step_begin < step_end) {
    uint4 wc_cur[kRows];
    std::uint32_t sb_cur[kRows];
    load_w((step_begin << 5U) + lane, wc_cur, sb_cur);
    for (std::uint32_t step = step_begin; step < step_end; ++step) {
      const std::uint32_t cur_c = (step << 5U) + lane;
      uint4 wc_nxt[kRows];
      std::uint32_t sb_nxt[kRows];
      if (step + 1U < step_end) {
        load_w(((step + 1U) << 5U) + lane, wc_nxt, sb_nxt);
      } else if (do_tail && lane < tail) {
        load_w((total_steps << 5U) + lane, wc_nxt, sb_nxt);
      }
      compute_step(cur_c, wc_cur, sb_cur, acc);
      if (step + 1U < step_end) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          wc_cur[r] = wc_nxt[r];
          sb_cur[r] = sb_nxt[r];
        }
      } else if (do_tail && lane < tail) {
        compute_step((total_steps << 5U) + lane, wc_nxt, sb_nxt, acc);
      }
    }
  } else if (do_tail && lane < tail) {
    uint4 wc[kRows];
    std::uint32_t sb[kRows];
    load_w((total_steps << 5U) + lane, wc, sb);
    compute_step((total_steps << 5U) + lane, wc, sb, acc);
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset);
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      warp_sums[r][warp] = acc[r];
    }
  }
  __syncthreads();
  DecodePdlLc();

  if (threadIdx.x == 0U) {
    float total0 = 0.0f;
#pragma unroll
    for (std::uint32_t w = 0U; w < kWarps; ++w) total0 += warp_sums[0][w];
    if constexpr (kGlu) {
      float total1 = 0.0f;
#pragma unroll
      for (std::uint32_t w = 0U; w < kWarps; ++w) total1 += warp_sums[1][w];
      const float g = total0 * RowScale(a.w, a.first + n);
      const float u = total1 * RowScale(a.w2, a.first2 + n);
      a.y[n] = Glu(a.glu, g, u, a.limit, a.up_limit);
    } else {
      float v = total0 * RowScale(a.w, a.first + n);
      if (a.c != nullptr) v += a.c[n];
      a.y[n] = v;
    }
  }
}

template <bool kGlu>
bool TryLaunchAffineBf16OffsetM1(const Args& a, Stream stream) {
  if (a.rows != 1U || a.vector_path != VectorPath::kAutoRows || a.outputs == 0U ||
      a.vector_split != 0U || a.vector_cluster != 0U || a.vector_input != 0U ||
      a.vector_mtile != 0U || a.order != nullptr || a.x == nullptr ||
      (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || !AffineBf16OffsetM1WeightFits(a.w)) {
    return false;
  }
  if constexpr (kGlu) {
    if (!AffineBf16OffsetM1WeightFits(a.w2) || a.w2.bits != a.w.bits || a.w2.k != a.w.k ||
        a.w2.group != a.w.group || a.order2 != nullptr || (a.x2 != nullptr && a.x2 != a.x)) {
      return false;
    }
  }
  const bool use_g64 =
      AffineBf16OffsetM1G64Aligned(a.w) && (!kGlu || AffineBf16OffsetM1G64Aligned(a.w2));
  const bool use_g32 =
      AffineBf16OffsetM1G32Aligned(a.w) && (!kGlu || AffineBf16OffsetM1G32Aligned(a.w2));
  const AffineDevice device = AffineDeviceOf();
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  const bool split_for_waves = device.mma && !device.clusters;
  auto* const s = static_cast<cudaStream_t>(stream);
  if (a.w.bits == 8U) {
    if (!use_g64 && !use_g32) return false;
    const auto launch_stream = [&]<std::uint32_t kOuts, std::uint32_t kLanes>() -> bool {
      constexpr std::uint32_t kSubWarps = (kAffineM1Warps * 32U) / kLanes;
      const dim3 grid(Blocks(a.outputs, kSubWarps * kOuts));
      if (use_g64) {
        return AffineLaunch<kAffineM1Warps * 32U>(
            AffineBf16OffsetM1Bit8StreamKernel<kGlu, false, kOuts, kLanes>, grid, 0U, s, 1U, a);
      }
      return AffineLaunch<kAffineM1Warps * 32U>(
          AffineBf16OffsetM1Bit8StreamKernel<kGlu, true, kOuts, kLanes>, grid, 0U, s, 1U, a);
    };
    if (a.w.k < 512U) {
      constexpr std::uint32_t kSubWarps16 = (kAffineM1Warps * 32U) / 16U;
      if constexpr (kGlu) {
        if (a.outputs >= 4U * sms * kSubWarps16 * 2U) {
          return launch_stream.template operator()<2U, 16U>();
        }
        return launch_stream.template operator()<1U, 16U>();
      } else {
        if (a.outputs >= 4U * sms * kSubWarps16 * 4U) {
          return launch_stream.template operator()<4U, 16U>();
        }
        if (a.outputs >= 2U * sms * kSubWarps16 * 2U) {
          return launch_stream.template operator()<2U, 16U>();
        }
        return launch_stream.template operator()<1U, 16U>();
      }
    }
    const std::uint32_t total_steps = a.w.k >> 9U;
    if (total_steps >= 8U && a.outputs <= 16U) {
      const dim3 grid(a.outputs);
      if (use_g64) {
        return AffineLaunch<8U * 32U>(AffineBf16OffsetM1Bit8WarpKReduceKernel<kGlu, false, 8U>,
                                      grid, 0U, s, 1U, a);
      }
      return AffineLaunch<8U * 32U>(AffineBf16OffsetM1Bit8WarpKReduceKernel<kGlu, true, 8U>, grid,
                                    0U, s, 1U, a);
    }
    if ((total_steps >= 2U && a.outputs <= 2U * sms) ||
        (total_steps >= 4U && a.outputs <= 4U * sms * kAffineM1Warps)) {
      const dim3 grid(a.outputs);
      if (use_g64) {
        return AffineLaunch<4U * 32U>(AffineBf16OffsetM1Bit8WarpKReduceKernel<kGlu, false, 4U>,
                                      grid, 0U, s, 1U, a);
      }
      return AffineLaunch<4U * 32U>(AffineBf16OffsetM1Bit8WarpKReduceKernel<kGlu, true, 4U>, grid,
                                    0U, s, 1U, a);
    }
    if constexpr (kGlu) {
      if (a.outputs >= 4U * sms * kAffineM1Warps * 2U) {
        return launch_stream.template operator()<2U, 32U>();
      }
      return launch_stream.template operator()<1U, 32U>();
    } else {
      if (a.outputs >= 4U * sms * kAffineM1Warps * 4U) {
        return launch_stream.template operator()<4U, 32U>();
      }
      if (a.outputs >= 2U * sms * kAffineM1Warps * 2U) {
        return launch_stream.template operator()<2U, 32U>();
      }
      return launch_stream.template operator()<1U, 32U>();
    }
  }
  if (a.w.bits != 4U) {
    if (!use_g64 && !use_g32) return false;
    constexpr std::uint32_t kOutsHi = kGlu ? 1U : 2U;
    const dim3 grid(Blocks(a.outputs, kAffineM1Warps * kOutsHi));
    const auto launch_hi = [&]<int kBits>() -> bool {
      if (use_g64) {
        return AffineLaunch<kAffineM1Warps * 32U>(
            AffineBf16OffsetM1Vec256Kernel<kGlu, false, kOutsHi, kBits>, grid, 0U, s, 1U, a);
      }
      return AffineLaunch<kAffineM1Warps * 32U>(
          AffineBf16OffsetM1Vec256Kernel<kGlu, true, kOutsHi, kBits>, grid, 0U, s, 1U, a);
    };
    if (a.w.bits == 5U) return launch_hi.template operator()<5>();
    if (a.w.bits == 6U) return launch_hi.template operator()<6>();
    return false;
  }
  if (split_for_waves) {
    if constexpr (kGlu) {
      if (Blocks(a.outputs, kAffineM1Warps * 2U) >= 3U * sms) {
        const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 2U));
        return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetSm86Vec128Kernel<1U, true, 2U>,
                                                  grid, 0U, s, 1U, a);
      }
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 1U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetSm86Vec128Kernel<1U, true, 1U>,
                                                grid, 0U, s, 1U, a);
    } else {
      if (Blocks(a.outputs, kAffineM1Warps * 4U) >= 4U * sms) {
        const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 4U));
        return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetSm86Vec128Kernel<1U, false, 4U>,
                                                  grid, 0U, s, 1U, a);
      }
      if (Blocks(a.outputs, kAffineM1Warps * 2U) >= 3U * sms) {
        const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 2U));
        return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetSm86Vec128Kernel<1U, false, 2U>,
                                                  grid, 0U, s, 1U, a);
      }
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 1U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetSm86Vec128Kernel<1U, false, 1U>,
                                                grid, 0U, s, 1U, a);
    }
  }
  if constexpr (kGlu) {
    if (use_g64) {
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 2U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Vec256Kernel<true, false, 2U>,
                                                grid, 0U, s, 1U, a);
    }
    if (use_g32) {
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 2U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Vec256Kernel<true, true, 2U>,
                                                grid, 0U, s, 1U, a);
    }
    if (a.outputs >= 2048U) {
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 4U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Kernel<true, 4U>, grid, 0U, s, 1U,
                                                a);
    }
    const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 2U));
    return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Kernel<true, 2U>, grid, 0U, s, 1U,
                                              a);
  } else {
    if (use_g64) {
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 4U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Vec256Kernel<false, false, 4U>,
                                                grid, 0U, s, 1U, a);
    }
    if (use_g32) {
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 4U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Vec256Kernel<false, true, 4U>,
                                                grid, 0U, s, 1U, a);
    }
    if (a.outputs >= 4096U) {
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 8U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Kernel<false, 8U>, grid, 0U, s,
                                                1U, a);
    }
    const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 4U));
    return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Kernel<false, 4U>, grid, 0U, s, 1U,
                                              a);
  }
}

// W19A: Direct-register, SMEM-staged exact-F32, 100%-coalesced uint4 (16B/lane =
// 32 weights/lane, 1024 weights/iter) zero-prepare GEMV/small-M (M=1..4) for 4-bit
// zero-point & symmetric affine weights (AWQ g128 F16-scale, GPTQ/CT g128 BF16-scale,
// CT32 symmetric BF16-scale, g64 zp/sym) on Ampere (sm_80..sm_89).
__device__ __forceinline__ float2 AffineUnpack2F16Sub(std::uint32_t v, std::uint32_t centre) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kMagic = Element2<__half>::kMagic;
  const std::uint32_t bits = (v & 0x000F000FU) | kMagic;
  __half2 h;
  __half2 c;
  std::memcpy(&h, &bits, 4);
  std::memcpy(&c, &centre, 4);
  return __half22float2(__hsub2(h, c));
#else
  const float zp = static_cast<float>(centre & 15U);
  return make_float2(static_cast<float>(v & 15U) - zp, static_cast<float>((v >> 16U) & 15U) - zp);
#endif
}

__device__ __forceinline__ float AffineM1Dot8Sub(std::uint32_t word, std::uint32_t centre,
                                                 float4 xa, float4 xb) {
  const float2 p0 = AffineUnpack2F16Sub(word, centre);
  const float2 p1 = AffineUnpack2F16Sub(word >> 4U, centre);
  const float2 p2 = AffineUnpack2F16Sub(word >> 8U, centre);
  const float2 p3 = AffineUnpack2F16Sub(word >> 12U, centre);
  float s0 = fmaf(p0.x, xa.x, 0.0f);
  float s1 = fmaf(p0.y, xb.x, 0.0f);
  s0 = fmaf(p1.x, xa.y, s0);
  s1 = fmaf(p1.y, xb.y, s1);
  s0 = fmaf(p2.x, xa.z, s0);
  s1 = fmaf(p2.y, xb.z, s1);
  s0 = fmaf(p3.x, xa.w, s0);
  s1 = fmaf(p3.y, xb.w, s1);
  return s0 + s1;
}

template <std::uint32_t kM, bool kGlu, std::uint32_t kOuts, bool kDistinctX>
__global__ void __launch_bounds__(kAffineM1Warps * 32U,
                                  (kM <= 2U && !(kDistinctX && kM == 2U)) ? 4 : 2)
    AffineZpVec128Kernel(const Args a) {
  static_assert(!kDistinctX || kGlu, "distinct gate/up input is only for GLU");
  constexpr std::uint32_t kRows = kGlu ? (kOuts * 2U) : kOuts;
  constexpr std::uint32_t kXInputs = kDistinctX ? 2U : 1U;
  constexpr std::uint32_t kStages = (kM * kXInputs <= 4U) ? 2U : 1U;
  __shared__ float4 x_smem[kStages][kXInputs][kM][32 * 9];

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((blockIdx.x * kAffineM1Warps) + warp) * kOuts;
  const bool active = (n0 < a.outputs);
  const std::uint32_t max_o = active ? (a.outputs - 1U - n0) : 0U;

  const std::uint32_t base_r0 = active ? (a.first + n0) : 0U;
  const std::uint8_t* const w0_base =
      a.w.data + (static_cast<std::uint64_t>(base_r0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const bool has_zp_buf = (a.w.biases != nullptr);
  const std::uint64_t zero_row =
      has_zp_buf ? ((((static_cast<std::uint64_t>(a.w.k / a.w.group) * 4U) + 7U) / 8U)) : 0U;
  const std::uint8_t* const z0_base =
      has_zp_buf ? (a.w.biases + (static_cast<std::uint64_t>(base_r0) * zero_row)) : nullptr;

  const std::uint32_t base_r1 = (kGlu && active) ? (a.first2 + n0) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(base_r1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const z1_base =
      (kGlu && has_zp_buf) ? (a.w2.biases + (static_cast<std::uint64_t>(base_r1) * zero_row))
                           : nullptr;

  const bool f16_scale = (a.w.scale_type & kAffineScaleElement) == 1U;
  const std::uint32_t grp_shift = (a.w.group == 32U) ? 0U : (a.w.group == 64U ? 1U : 2U);
  const std::uint32_t chunks = a.w.k >> 5U;
  const std::uint32_t full_iters = chunks >> 5U;
  const std::uint32_t tail = chunks & 31U;

  const auto decode_scale = [&](std::uint32_t sb) -> float {
    return f16_scale ? __half2float(__ushort_as_half(static_cast<unsigned short>(sb)))
                     : __uint_as_float(sb << 16U);
  };
  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], float (&sv)[kRows],
                          std::uint32_t (&ctr)[kRows]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t grp = c >> grp_shift;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        wc[o * 2U] = __ldg(reinterpret_cast<const uint4*>(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff));
        wc[(o * 2U) + 1U] = __ldg(reinterpret_cast<const uint4*>(
            w1_base + (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_coff));
        const std::uint32_t sb0 =
            __ldg(reinterpret_cast<const std::uint16_t*>(
                      s0_base + (static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes)) +
                  grp);
        const std::uint32_t sb1 =
            __ldg(reinterpret_cast<const std::uint16_t*>(
                      s1_base + (static_cast<std::uint64_t>(ro) * a.w2.scale_row_bytes)) +
                  grp);
        sv[o * 2U] = decode_scale(sb0);
        sv[(o * 2U) + 1U] = decode_scale(sb1);
        if (has_zp_buf) {
          const std::uint32_t zb0 =
              __ldg(z0_base + (static_cast<std::uint64_t>(ro) * zero_row) + (grp >> 1U));
          const std::uint32_t zb1 =
              __ldg(z1_base + (static_cast<std::uint64_t>(ro) * zero_row) + (grp >> 1U));
          const std::uint32_t zp0 = (grp & 1U) != 0U ? ((zb0 >> 4U) & 15U) : (zb0 & 15U);
          const std::uint32_t zp1 = (grp & 1U) != 0U ? ((zb1 >> 4U) & 15U) : (zb1 & 15U);
          ctr[o * 2U] = Element2<__half>::kMagic | zp0 | (zp0 << 16U);
          ctr[(o * 2U) + 1U] = Element2<__half>::kMagic | zp1 | (zp1 << 16U);
        } else {
          constexpr std::uint32_t kSymCentre = Element2<__half>::kMagic | 8U | (8U << 16U);
          ctr[o * 2U] = kSymCentre;
          ctr[(o * 2U) + 1U] = kSymCentre;
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        wc[r] = __ldg(reinterpret_cast<const uint4*>(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff));
        const std::uint32_t sb =
            __ldg(reinterpret_cast<const std::uint16_t*>(
                      s0_base + (static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes)) +
                  grp);
        sv[r] = decode_scale(sb);
        if (has_zp_buf) {
          const std::uint32_t zb =
              __ldg(z0_base + (static_cast<std::uint64_t>(ro) * zero_row) + (grp >> 1U));
          const std::uint32_t zp = (grp & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U);
          ctr[r] = Element2<__half>::kMagic | zp | (zp << 16U);
        } else {
          ctr[r] = Element2<__half>::kMagic | 8U | (8U << 16U);
        }
      }
    }
  };

  DecodePdlSync();
  uint4 wc_cur[kRows];
  float sv_cur[kRows];
  std::uint32_t ctr_cur[kRows];
  if (full_iters > 0U) {
    if (active) load_w(lane, wc_cur, sv_cur, ctr_cur);
  } else if (active && lane < tail) {
    load_w(lane, wc_cur, sv_cur, ctr_cur);
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_chunk, std::uint32_t valid_chunks) {
    const auto load_one = [&](std::uint32_t xin, const float* x_ptr) {
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        const auto* const x_base =
            reinterpret_cast<const float4*>(x_ptr + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                            (static_cast<std::uint64_t>(base_chunk) << 5U));
#pragma unroll
        for (std::uint32_t i = 0U; i < 2U; ++i) {
          const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
          const std::uint32_t ch = idx >> 3U;
          const std::uint32_t vec = idx & 7U;
          if (ch < valid_chunks) {
            x_smem[stage][xin][m][(ch * 9U) + vec] = x_base[idx];
          }
        }
      }
    };
    load_one(0U, a.x);
    if constexpr (kDistinctX) {
      load_one(1U, a.x2);
    }
  };

  const auto compute_chunk = [&](int stage, const uint4(&wc)[kRows], const float (&sv)[kRows],
                                 const std::uint32_t (&ctr)[kRows], float (&acc)[kRows][kM]) {
    if constexpr (kM == 1U) {
      const float4* const x4_0 = &x_smem[stage][0][0][lane * 9U];
      const float4* const x4_1 = kDistinctX ? &x_smem[stage][1][0][lane * 9U] : x4_0;
      float qd[kRows];
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa0 = x4_0[2 * q];
        const float4 xb0 = x4_0[(2 * q) + 1];
        float4 xa1 = xa0;
        float4 xb1 = xb0;
        if constexpr (kDistinctX) {
          xa1 = x4_1[2 * q];
          xb1 = x4_1[(2 * q) + 1];
        }
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          const bool use1 = kDistinctX && ((r & 1U) != 0U);
          qd[r] += AffineM1Dot8Sub(word, ctr[r], use1 ? xa1 : xa0, use1 ? xb1 : xb0);
        }
      }
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        acc[r][0] = fmaf(sv[r], qd[r], acc[r][0]);
      }
    } else {
      float qd[kRows][kM];
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
#pragma unroll
        for (std::uint32_t m = 0U; m < kM; ++m) qd[r][m] = 0.0f;
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          const float2 p0 = AffineUnpack2F16Sub(word, ctr[r]);
          const float2 p1 = AffineUnpack2F16Sub(word >> 4U, ctr[r]);
          const float2 p2 = AffineUnpack2F16Sub(word >> 8U, ctr[r]);
          const float2 p3 = AffineUnpack2F16Sub(word >> 12U, ctr[r]);
          const std::uint32_t xin = kDistinctX ? (r & 1U) : 0U;
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            const float4 xa =
                x_smem[stage][xin][m][(lane * 9U) + static_cast<std::uint32_t>(2 * q)];
            const float4 xb =
                x_smem[stage][xin][m][(lane * 9U) + static_cast<std::uint32_t>((2 * q) + 1)];
            float s0 = fmaf(p0.x, xa.x, 0.0f);
            float s1 = fmaf(p0.y, xb.x, 0.0f);
            s0 = fmaf(p1.x, xa.y, s0);
            s1 = fmaf(p1.y, xb.y, s1);
            s0 = fmaf(p2.x, xa.z, s0);
            s1 = fmaf(p2.y, xb.z, s1);
            s0 = fmaf(p3.x, xa.w, s0);
            s1 = fmaf(p3.y, xb.w, s1);
            qd[r][m] += (s0 + s1);
          }
        }
      }
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
#pragma unroll
        for (std::uint32_t m = 0U; m < kM; ++m) {
          acc[r][m] = fmaf(sv[r], qd[r][m], acc[r][m]);
        }
      }
    }
  };

  float acc[kRows][kM];
#pragma unroll
  for (std::uint32_t r = 0U; r < kRows; ++r) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) acc[r][m] = 0.0f;
  }

  if (full_iters == 0U) {
    load_x_stage(0, 0U, tail);
    __syncthreads();
    if (active && lane < tail) {
      compute_chunk(0, wc_cur, sv_cur, ctr_cur, acc);
    }
  } else {
    load_x_stage(0, 0U, 32U);
    __syncthreads();
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      const int cur_stage = (kStages == 2U) ? static_cast<int>(iter & 1U) : 0;
      const int nxt_stage = (kStages == 2U) ? (cur_stage ^ 1) : 0;
      uint4 wc_nxt[kRows];
      float sv_nxt[kRows];
      std::uint32_t ctr_nxt[kRows];
      if (iter + 1U < full_iters) {
        if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sv_nxt, ctr_nxt);
        if constexpr (kStages == 2U) {
          load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
        }
      } else if (tail != 0U) {
        if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_nxt, sv_nxt, ctr_nxt);
        if constexpr (kStages == 2U) {
          load_x_stage(nxt_stage, full_iters << 5U, tail);
        }
      }
      if (active) {
        compute_chunk(cur_stage, wc_cur, sv_cur, ctr_cur, acc);
      }
      if (iter + 1U < full_iters) {
        if constexpr (kStages == 1U) {
          __syncthreads();
          load_x_stage(0, (iter + 1U) << 5U, 32U);
        }
        __syncthreads();
        if (active) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kRows; ++r) {
            wc_cur[r] = wc_nxt[r];
            sv_cur[r] = sv_nxt[r];
            ctr_cur[r] = ctr_nxt[r];
          }
        }
      } else if (tail != 0U) {
        if constexpr (kStages == 1U) {
          __syncthreads();
          load_x_stage(0, full_iters << 5U, tail);
        }
        __syncthreads();
        if (active && lane < tail) {
          compute_chunk(nxt_stage, wc_nxt, sv_nxt, ctr_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        acc[r][m] += __shfl_down_sync(0xFFFFFFFFU, acc[r][m], offset);
      }
    }
  }
  if (lane == 0U) {
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t n = n0 + o;
        if (n < a.outputs) {
          const float rsg = RowScale(a.w, a.first + n);
          const float rsu = RowScale(a.w2, a.first2 + n);
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            const float g = acc[o * 2U][m] * rsg;
            const float u = acc[(o * 2U) + 1U][m] * rsu;
            a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + n] =
                Glu(a.glu, g, u, a.limit, a.up_limit);
          }
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t n = n0 + r;
        if (n < a.outputs) {
          const float rs = RowScale(a.w, a.first + n);
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            float v = acc[r][m] * rs;
            if (a.c != nullptr) v += a.c[(static_cast<std::uint64_t>(m) * a.c_stride) + n];
            if (a.relu2) v = v > 0.0f ? v * v : 0.0f;
            a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + n] = v;
          }
        }
      }
    }
  }
}

template <std::uint32_t kM, std::uint32_t kOuts, bool kMultiX>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, kM <= 2U ? 4 : 2)
    AffineZpVec128MultiKernel(const MultiArgs a) {
  constexpr std::uint32_t kTileOut = kAffineM1Warps * kOuts;
  __shared__ float4 x_smem[2][kM][32 * 9];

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
  const std::uint64_t y_stride = a.y_stride[proj];

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (warp * kOuts);
  const bool active = (n0 < outputs);
  const std::uint32_t max_o = active ? (outputs - 1U - n0) : 0U;

  const std::uint32_t base_r = active ? (first + n0) : 0U;
  const std::uint8_t* const w_base = p.data + (static_cast<std::uint64_t>(base_r) * p.row_bytes);
  const std::uint8_t* const s_base =
      p.scales + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);
  const bool has_zp_buf = (p.biases != nullptr);
  const std::uint64_t zero_row =
      has_zp_buf ? ((((static_cast<std::uint64_t>(p.k / p.group) * 4U) + 7U) / 8U)) : 0U;
  const std::uint8_t* const z_base =
      has_zp_buf ? (p.biases + (static_cast<std::uint64_t>(base_r) * zero_row)) : nullptr;

  const bool f16_scale = (p.scale_type & kAffineScaleElement) == 1U;
  const std::uint32_t grp_shift = (p.group == 32U) ? 0U : (p.group == 64U ? 1U : 2U);
  const std::uint32_t chunks = p.k >> 5U;
  const std::uint32_t full_iters = chunks >> 5U;
  const std::uint32_t tail = chunks & 31U;

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kOuts], float (&sv)[kOuts],
                          std::uint32_t (&ctr)[kOuts]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t grp = c >> grp_shift;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      wc[r] = __ldg(reinterpret_cast<const uint4*>(
          w_base + (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_coff));
      const std::uint32_t sb =
          __ldg(reinterpret_cast<const std::uint16_t*>(
                    s_base + (static_cast<std::uint64_t>(ro) * p.scale_row_bytes)) +
                grp);
      sv[r] = f16_scale ? __half2float(__ushort_as_half(static_cast<unsigned short>(sb)))
                        : __uint_as_float(sb << 16U);
      if (has_zp_buf) {
        const std::uint32_t zb =
            __ldg(z_base + (static_cast<std::uint64_t>(ro) * zero_row) + (grp >> 1U));
        const std::uint32_t zp = (grp & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U);
        ctr[r] = Element2<__half>::kMagic | zp | (zp << 16U);
      } else {
        ctr[r] = Element2<__half>::kMagic | 8U | (8U << 16U);
      }
    }
  };

  DecodePdlSync();
  uint4 wc_cur[kOuts];
  float sv_cur[kOuts];
  std::uint32_t ctr_cur[kOuts];
  if (full_iters > 0U) {
    if (active) load_w(lane, wc_cur, sv_cur, ctr_cur);
  } else if (active && lane < tail) {
    load_w(lane, wc_cur, sv_cur, ctr_cur);
  }

  const float* const x_proj =
      kMultiX ? (a.x + (static_cast<std::uint64_t>(a.order_idx[proj]) * a.rows * p.k)) : a.x;
  const auto load_x_stage = [&](int stage, std::uint32_t base_chunk, std::uint32_t valid_chunks) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      const auto* const x_base =
          reinterpret_cast<const float4*>(x_proj + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                          (static_cast<std::uint64_t>(base_chunk) << 5U));
#pragma unroll
      for (std::uint32_t i = 0U; i < 2U; ++i) {
        const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
        const std::uint32_t ch = idx >> 3U;
        const std::uint32_t vec = idx & 7U;
        if (ch < valid_chunks) {
          x_smem[stage][m][(ch * 9U) + vec] = x_base[idx];
        }
      }
    }
  };

  const auto compute_chunk = [&](int stage, const uint4(&wc)[kOuts], const float (&sv)[kOuts],
                                 const std::uint32_t (&ctr)[kOuts], float (&acc)[kOuts][kM]) {
    if constexpr (kM == 1U) {
      const float4* const x4 = &x_smem[stage][0][lane * 9U];
      float qd[kOuts];
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) qd[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          qd[r] += AffineM1Dot8Sub(word, ctr[r], xa, xb);
        }
      }
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        acc[r][0] = fmaf(sv[r], qd[r], acc[r][0]);
      }
    } else {
      float qd[kOuts][kM];
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
#pragma unroll
        for (std::uint32_t m = 0U; m < kM; ++m) qd[r][m] = 0.0f;
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          const float2 p0 = AffineUnpack2F16Sub(word, ctr[r]);
          const float2 p1 = AffineUnpack2F16Sub(word >> 4U, ctr[r]);
          const float2 p2 = AffineUnpack2F16Sub(word >> 8U, ctr[r]);
          const float2 p3 = AffineUnpack2F16Sub(word >> 12U, ctr[r]);
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            const float4 xa = x_smem[stage][m][(lane * 9U) + static_cast<std::uint32_t>(2 * q)];
            const float4 xb =
                x_smem[stage][m][(lane * 9U) + static_cast<std::uint32_t>((2 * q) + 1)];
            float s0 = fmaf(p0.x, xa.x, 0.0f);
            float s1 = fmaf(p0.y, xb.x, 0.0f);
            s0 = fmaf(p1.x, xa.y, s0);
            s1 = fmaf(p1.y, xb.y, s1);
            s0 = fmaf(p2.x, xa.z, s0);
            s1 = fmaf(p2.y, xb.z, s1);
            s0 = fmaf(p3.x, xa.w, s0);
            s1 = fmaf(p3.y, xb.w, s1);
            qd[r][m] += (s0 + s1);
          }
        }
      }
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
#pragma unroll
        for (std::uint32_t m = 0U; m < kM; ++m) {
          acc[r][m] = fmaf(sv[r], qd[r][m], acc[r][m]);
        }
      }
    }
  };

  float acc[kOuts][kM];
#pragma unroll
  for (std::uint32_t r = 0U; r < kOuts; ++r) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) acc[r][m] = 0.0f;
  }

  if (full_iters == 0U) {
    load_x_stage(0, 0U, tail);
    __syncthreads();
    if (active && lane < tail) {
      compute_chunk(0, wc_cur, sv_cur, ctr_cur, acc);
    }
  } else {
    load_x_stage(0, 0U, 32U);
    __syncthreads();
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      const int cur_stage = static_cast<int>(iter & 1U);
      const int nxt_stage = cur_stage ^ 1;
      uint4 wc_nxt[kOuts];
      float sv_nxt[kOuts];
      std::uint32_t ctr_nxt[kOuts];
      if (iter + 1U < full_iters) {
        if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sv_nxt, ctr_nxt);
        load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
      } else if (tail != 0U) {
        if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_nxt, sv_nxt, ctr_nxt);
        load_x_stage(nxt_stage, full_iters << 5U, tail);
      }
      if (active) {
        compute_chunk(cur_stage, wc_cur, sv_cur, ctr_cur, acc);
      }
      if (iter + 1U < full_iters) {
        __syncthreads();
        if (active) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kOuts; ++r) {
            wc_cur[r] = wc_nxt[r];
            sv_cur[r] = sv_nxt[r];
            ctr_cur[r] = ctr_nxt[r];
          }
        }
      } else if (tail != 0U) {
        __syncthreads();
        if (active && lane < tail) {
          compute_chunk(nxt_stage, wc_nxt, sv_nxt, ctr_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        acc[r][m] += __shfl_down_sync(0xFFFFFFFFU, acc[r][m], offset);
      }
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t n = n0 + r;
      if (n < outputs) {
        const float rs = RowScale(p, first + n);
#pragma unroll
        for (std::uint32_t m = 0U; m < kM; ++m) {
          y_base[(static_cast<std::uint64_t>(m) * y_stride) + n] = acc[r][m] * rs;
        }
      }
    }
  }
}

bool AffineZpVec128WeightFits(const Operand& w) {
  const std::uint8_t elem = w.scale_type & kAffineScaleElement;
  return w.bits == 4U && (w.scale_type & kAffineZeroPoint) != 0U &&
         (w.group == 32U || w.group == 64U || w.group == 128U) && (elem == 1U || elem == 2U) &&
         w.k >= 32U && (w.k % 32U) == 0U &&
         (reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U && (w.row_bytes & 15U) == 0U;
}

template <std::uint32_t kM, bool kGlu, bool kDistinctX>
bool LaunchAffineZpVec128For(const Args& a, std::uint32_t sms, cudaStream_t s) {
  if constexpr (kGlu) {
    if constexpr (kM == 1U) {
      if (Blocks(a.outputs, kAffineM1Warps * 2U) >= 2U * sms) {
        return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128Kernel<kM, true, 2U, kDistinctX>,
                                                  dim3(Blocks(a.outputs, kAffineM1Warps * 2U)), 0U,
                                                  s, 1U, a);
      }
    }
    return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128Kernel<kM, true, 1U, kDistinctX>,
                                              dim3(Blocks(a.outputs, kAffineM1Warps * 1U)), 0U, s,
                                              1U, a);
  } else {
    if constexpr (kM == 1U) {
      if (Blocks(a.outputs, kAffineM1Warps * 4U) >= 6U * sms) {
        return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128Kernel<kM, false, 4U, kDistinctX>,
                                                  dim3(Blocks(a.outputs, kAffineM1Warps * 4U)), 0U,
                                                  s, 1U, a);
      }
    }
    if (Blocks(a.outputs, kAffineM1Warps * 2U) >= 2U * sms) {
      return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128Kernel<kM, false, 2U, kDistinctX>,
                                                dim3(Blocks(a.outputs, kAffineM1Warps * 2U)), 0U, s,
                                                1U, a);
    }
    return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128Kernel<kM, false, 1U, kDistinctX>,
                                              dim3(Blocks(a.outputs, kAffineM1Warps * 1U)), 0U, s,
                                              1U, a);
  }
}

template <bool kGlu>
bool TryLaunchAffineZpVec128(const Args& a, Stream stream) {
  const AffineDevice device = AffineDeviceOf();
  const bool permuted = (a.order != nullptr);
  if (device.arch < 80 || device.arch >= 90 || a.rows < 1U || a.rows > 4U ||
      a.vector_path != VectorPath::kAutoRows || a.outputs == 0U || a.vector_split != 0U ||
      a.vector_cluster != 0U || a.vector_input != 0U || a.vector_mtile != 0U || a.x == nullptr ||
      !AffineZpVec128WeightFits(a.w)) {
    return false;
  }
  if (permuted) {
    if (a.gather_scratch == nullptr ||
        (reinterpret_cast<std::uintptr_t>(a.gather_scratch) & 15U) != 0U) {
      return false;
    }
  } else {
    if ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U) {
      return false;
    }
  }
  bool distinct_x = false;
  if constexpr (kGlu) {
    if (!AffineZpVec128WeightFits(a.w2) || a.w2.k != a.w.k || a.w2.group != a.w.group ||
        a.w2.scale_type != a.w.scale_type || (a.w2.biases != nullptr) != (a.w.biases != nullptr) ||
        (a.x2 != nullptr && a.x2 != a.x)) {
      return false;
    }
    if (!permuted) {
      if (a.order2 != nullptr) return false;
    } else if (a.order2 != nullptr && a.order2 != a.order) {
      distinct_x = true;
    }
  }
  if (a.rows >= 2U && device.l2_bytes > 0U && AffineCodes<kGlu>(a) >= device.l2_bytes) {
    return false;
  }
  Args mat = a;
  if (permuted) {
    if (auto ok = MaterializePermutedInput<kGlu>(mat, stream); !ok) return false;
  }
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  auto* const s = static_cast<cudaStream_t>(stream);
  switch (mat.rows) {
    case 1U:
      if constexpr (kGlu) {
        if (distinct_x) return LaunchAffineZpVec128For<1U, kGlu, true>(mat, sms, s);
      }
      return LaunchAffineZpVec128For<1U, kGlu, false>(mat, sms, s);
    case 2U:
      if constexpr (kGlu) {
        if (distinct_x) return LaunchAffineZpVec128For<2U, kGlu, true>(mat, sms, s);
      }
      return LaunchAffineZpVec128For<2U, kGlu, false>(mat, sms, s);
    case 3U:
      if constexpr (kGlu) {
        if (distinct_x) return LaunchAffineZpVec128For<3U, kGlu, true>(mat, sms, s);
      }
      return LaunchAffineZpVec128For<3U, kGlu, false>(mat, sms, s);
    case 4U:
      if constexpr (kGlu) {
        if (distinct_x) return LaunchAffineZpVec128For<4U, kGlu, true>(mat, sms, s);
      }
      return LaunchAffineZpVec128For<4U, kGlu, false>(mat, sms, s);
    default:
      return false;
  }
}

template <std::uint32_t kM, bool kMultiX>
bool LaunchAffineZpVec128MultiFor(const MultiArgs& a, std::uint32_t sms, cudaStream_t s) {
  auto count_tiles = [&](std::uint32_t outs_per_warp) {
    const std::uint32_t tile_out = kAffineM1Warps * outs_per_warp;
    std::uint32_t total = 0U;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      total += (a.outputs[i] + tile_out - 1U) / tile_out;
    }
    return total;
  };
  const std::uint32_t t2 = count_tiles(2U);
  if (t2 >= 2U * sms) {
    return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128MultiKernel<kM, 2U, kMultiX>, dim3(t2),
                                              0U, s, 1U, a);
  }
  const std::uint32_t t1 = count_tiles(1U);
  return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128MultiKernel<kM, 1U, kMultiX>, dim3(t1),
                                            0U, s, 1U, a);
}

bool TryLaunchAffineZpVec128Multi(const MultiArgs& a, const AffineDevice& device, cudaStream_t s) {
  if (device.arch < 80 || device.arch >= 90 || a.rows < 1U || a.rows > 4U || a.x == nullptr) {
    return false;
  }
  if (!a.permuted &&
      ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U)) {
    return false;
  }
  std::uint64_t total_codes = 0U;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!AffineZpVec128WeightFits(a.w[i]) || a.w[i].k != a.w[0].k || a.w[i].group != a.w[0].group ||
        a.w[i].scale_type != a.w[0].scale_type ||
        (a.w[i].biases != nullptr) != (a.w[0].biases != nullptr) || a.outputs[i] == 0U) {
      return false;
    }
    if (a.permuted && a.w[i].input_order == nullptr) return false;
    total_codes += (static_cast<std::uint64_t>(a.outputs[i]) * a.w[0].k) / 2U;
  }
  if (a.rows >= 2U && device.l2_bytes > 0U && total_codes >= device.l2_bytes) {
    return false;
  }
  MultiArgs mat = a;
  bool multi_x = false;
  if (a.permuted) {
    if (a.num_orders == 0U || a.num_orders > kMaxMultiProjs) return false;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      if (a.w[i].input_order == nullptr || a.order_idx[i] >= a.num_orders) return false;
    }
    const std::uint64_t row_elems = static_cast<std::uint64_t>(a.rows) * a.w[0].k;
    if (a.num_orders == 1U) {
      if (a.gather_scratch == nullptr ||
          (reinterpret_cast<std::uintptr_t>(a.gather_scratch) & 15U) != 0U) {
        return false;
      }
      if (auto ok = LaunchGatherColumns({.order = a.w[0].input_order,
                                         .k = a.w[0].k,
                                         .x = a.x,
                                         .rows = a.rows,
                                         .x_stride = a.x_stride,
                                         .out = a.gather_scratch},
                                        s);
          !ok) {
        return false;
      }
      mat.x = a.gather_scratch;
      mat.x_stride = a.w[0].k;
      mat.permuted = false;
    } else {
      const std::uint64_t need_bytes =
          static_cast<std::uint64_t>(a.num_orders) * row_elems * sizeof(float);
      if (a.prepared == nullptr || a.prepared_bytes < need_bytes ||
          (reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) != 0U) {
        return false;
      }
      auto* const dst_base = static_cast<float*>(a.prepared);
      bool done[kMaxMultiProjs] = {};
      for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
        const std::uint32_t u = a.order_idx[i];
        if (done[u]) continue;
        done[u] = true;
        if (auto ok = LaunchGatherColumns({.order = a.w[i].input_order,
                                           .k = a.w[0].k,
                                           .x = a.x,
                                           .rows = a.rows,
                                           .x_stride = a.x_stride,
                                           .out = dst_base + (u * row_elems)},
                                          s);
            !ok) {
          return false;
        }
      }
      mat.x = dst_base;
      mat.x_stride = a.w[0].k;
      mat.permuted = false;
      multi_x = true;
    }
  }
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  switch (mat.rows) {
    case 1U:
      return multi_x ? LaunchAffineZpVec128MultiFor<1U, true>(mat, sms, s)
                     : LaunchAffineZpVec128MultiFor<1U, false>(mat, sms, s);
    case 2U:
      return multi_x ? LaunchAffineZpVec128MultiFor<2U, true>(mat, sms, s)
                     : LaunchAffineZpVec128MultiFor<2U, false>(mat, sms, s);
    case 3U:
      return multi_x ? LaunchAffineZpVec128MultiFor<3U, true>(mat, sms, s)
                     : LaunchAffineZpVec128MultiFor<3U, false>(mat, sms, s);
    case 4U:
      return multi_x ? LaunchAffineZpVec128MultiFor<4U, true>(mat, sms, s)
                     : LaunchAffineZpVec128MultiFor<4U, false>(mat, sms, s);
    default:
      return false;
  }
}

// W25C: Register-direct m16n8k16 4-bit zero-point/symmetric affine small-M (M=2..8)
// kernel for sm_80..sm_89 (AWQ Half1, GPTQ permuted_split, CT W4A16 g=128).
// Loads 2x uint4 (128B contiguous cache line = 256 weights = 2 groups of 128) per
// 4-lane row-pair, unpacks (q - zp) directly to __half2/__nv_bfloat162 via CodePair<T>,
// and issues mma.sync.aligned.m16n8k16 with zero SMEM weight ring and zero prepare pass.
template <class T>
__device__ __forceinline__ std::uint32_t AffineZpPack2(float a, float b) {
  if constexpr (std::is_same_v<T, __half>) {
    const __half2 h = __floats2half2_rn(a, b);
    std::uint32_t out = 0U;
    std::memcpy(&out, &h, 4);
    return out;
  } else {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    std::uint32_t out = 0U;
    std::memcpy(&out, &h, 4);
    return out;
  }
}

template <class T>
__global__ void __launch_bounds__(128, 4)
    AffineZpMma256Kernel(const Args a, float* partials, std::uint32_t split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kWarps = 4U;
  constexpr std::uint32_t kThreads = kWarps * 32U;
  constexpr std::uint32_t kTileOut = kWarps * 16U;
  constexpr std::uint32_t kKIter = 256U;
  constexpr std::uint32_t kXStride = (kKIter / 2U) + 2U;
  __shared__ std::uint32_t x_smem[2][8][kXStride];

  const std::uint32_t total_iters = a.w.k / kKIter;
  const std::uint32_t sp = blockIdx.y;
  const std::uint32_t iter_begin = (total_iters * sp) / split_k;
  const std::uint32_t iter_end = (total_iters * (sp + 1U)) / split_k;
  if (iter_begin >= iter_end) return;

  DecodePdlSync();

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t n0 = (blockIdx.x * kTileOut) + (warp * 16U);
  const std::uint32_t max_o = a.outputs - 1U;
  const std::uint32_t r0 = a.first + min(n0 + g, max_o);
  const std::uint32_t r1 = a.first + min(n0 + g + 8U, max_o);

  const std::uint8_t* const w0_base = a.w.data + (static_cast<std::uint64_t>(r0) * a.w.row_bytes);
  const std::uint8_t* const w1_base = a.w.data + (static_cast<std::uint64_t>(r1) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(r0) * a.w.scale_row_bytes);
  const std::uint8_t* const s1_base =
      a.w.scales + (static_cast<std::uint64_t>(r1) * a.w.scale_row_bytes);
  const bool has_zp_buf = (a.w.biases != nullptr);
  const std::uint64_t zero_row =
      has_zp_buf ? (((static_cast<std::uint64_t>(a.w.k >> 7U) * 4U) + 7U) / 8U) : 0U;
  const std::uint8_t* const z0_base =
      has_zp_buf ? (a.w.biases + (static_cast<std::uint64_t>(r0) * zero_row)) : nullptr;
  const std::uint8_t* const z1_base =
      has_zp_buf ? (a.w.biases + (static_cast<std::uint64_t>(r1) * zero_row)) : nullptr;
  const bool f16_scale = (a.w.scale_type & kAffineScaleElement) == 1U;

  const auto decode_scale = [&](std::uint32_t sb) -> float {
    return f16_scale ? __half2float(__ushort_as_half(static_cast<unsigned short>(sb)))
                     : __uint_as_float(sb << 16U);
  };

  const auto load_x = [&](int stage, std::uint32_t k0) {
    constexpr std::uint32_t kGroups8 = kKIter / 8U;
    const std::uint32_t total = a.rows * kGroups8;
    for (std::uint32_t idx = threadIdx.x; idx < total; idx += kThreads) {
      const std::uint32_t m = idx / kGroups8;
      const std::uint32_t g8 = idx - (m * kGroups8);
      const float* const xp = a.x + (static_cast<std::uint64_t>(m) * a.x_stride) + k0 + (g8 * 8U);
      const float4 va = *reinterpret_cast<const float4*>(xp);
      const float4 vb = *reinterpret_cast<const float4*>(xp + 4U);
      std::uint32_t* const dst = &x_smem[stage][m][g8 * 4U];
      dst[0] = AffineZpPack2<T>(va.x, vb.x);
      dst[1] = AffineZpPack2<T>(va.y, vb.y);
      dst[2] = AffineZpPack2<T>(va.z, vb.z);
      dst[3] = AffineZpPack2<T>(va.w, vb.w);
    }
  };

  const auto load_w = [&](std::uint32_t k0, uint4(&w0)[2], uint4(&w1)[2], float (&sc0)[2],
                          float (&sc1)[2], std::uint32_t (&c0)[2], std::uint32_t (&c1)[2]) {
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      const std::uint32_t ks = k0 + (static_cast<std::uint32_t>(st) * 128U);
      const std::uint64_t off =
          (static_cast<std::uint64_t>(ks) >> 1U) + (static_cast<std::uint64_t>(q) << 4U);
      w0[st] = __ldg(reinterpret_cast<const uint4*>(w0_base + off));
      w1[st] = __ldg(reinterpret_cast<const uint4*>(w1_base + off));
      const std::uint32_t grp = ks >> 7U;
      const std::uint32_t sb0 = __ldg(reinterpret_cast<const std::uint16_t*>(s0_base) + grp);
      const std::uint32_t sb1 = __ldg(reinterpret_cast<const std::uint16_t*>(s1_base) + grp);
      sc0[st] = decode_scale(sb0);
      sc1[st] = decode_scale(sb1);
      if (has_zp_buf) {
        const std::uint32_t zb0 = __ldg(z0_base + (grp >> 1U));
        const std::uint32_t zb1 = __ldg(z1_base + (grp >> 1U));
        const std::uint32_t zp0 = (grp & 1U) != 0U ? ((zb0 >> 4U) & 15U) : (zb0 & 15U);
        const std::uint32_t zp1 = (grp & 1U) != 0U ? ((zb1 >> 4U) & 15U) : (zb1 & 15U);
        c0[st] = Element2<T>::kMagic | zp0 | (zp0 << 16U);
        c1[st] = Element2<T>::kMagic | zp1 | (zp1 << 16U);
      } else {
        constexpr std::uint32_t kSymCentre = Element2<T>::kMagic | 8U | (8U << 16U);
        c0[st] = kSymCentre;
        c1[st] = kSymCentre;
      }
    }
  };

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint4 w0_cur[2];
  uint4 w1_cur[2];
  float sc0_cur[2];
  float sc1_cur[2];
  std::uint32_t c0_cur[2];
  std::uint32_t c1_cur[2];

  load_w(iter_begin * kKIter, w0_cur, w1_cur, sc0_cur, sc1_cur, c0_cur, c1_cur);
  load_x(0, iter_begin * kKIter);
  __syncthreads();

  for (std::uint32_t iter = iter_begin; iter < iter_end; ++iter) {
    const int cur = static_cast<int>((iter - iter_begin) & 1U);
    const int nxt = cur ^ 1;
    uint4 w0_nxt[2];
    uint4 w1_nxt[2];
    float sc0_nxt[2];
    float sc1_nxt[2];
    std::uint32_t c0_nxt[2];
    std::uint32_t c1_nxt[2];
    if (iter + 1U < iter_end) {
      load_w((iter + 1U) * kKIter, w0_nxt, w1_nxt, sc0_nxt, sc1_nxt, c0_nxt, c1_nxt);
      load_x(nxt, (iter + 1U) * kKIter);
    }

#pragma unroll
    for (int st = 0; st < 2; ++st) {
      float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].x, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].y, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].x, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].y, h, 4);
          const std::uint32_t af[4] = {CodePair<T>(u0, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v0, static_cast<int>(q), c1_cur[st]),
                                       CodePair<T>(u1, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v1, static_cast<int>(q), c1_cur[st])};
          const std::uint32_t xoff =
              (static_cast<std::uint32_t>(st) * 64U) + (static_cast<std::uint32_t>(h) * 16U) + q;
          const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
          const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
          Mma<T>(part, af, xb0, xb1);
        }
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].z, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].w, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].z, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].w, h, 4);
          const std::uint32_t af[4] = {CodePair<T>(u0, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v0, static_cast<int>(q), c1_cur[st]),
                                       CodePair<T>(u1, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v1, static_cast<int>(q), c1_cur[st])};
          const std::uint32_t xoff = (static_cast<std::uint32_t>(st) * 64U) +
                                     (static_cast<std::uint32_t>(h) * 16U) + 8U + q;
          const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
          const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
          Mma<T>(part, af, xb0, xb1);
        }
      }
      acc[0] = fmaf(sc0_cur[st], part[0], acc[0]);
      acc[1] = fmaf(sc0_cur[st], part[1], acc[1]);
      acc[2] = fmaf(sc1_cur[st], part[2], acc[2]);
      acc[3] = fmaf(sc1_cur[st], part[3], acc[3]);
    }

    if (iter + 1U < iter_end) {
      __syncthreads();
#pragma unroll
      for (int st = 0; st < 2; ++st) {
        w0_cur[st] = w0_nxt[st];
        w1_cur[st] = w1_nxt[st];
        sc0_cur[st] = sc0_nxt[st];
        sc1_cur[st] = sc1_nxt[st];
        c0_cur[st] = c0_nxt[st];
        c1_cur[st] = c1_nxt[st];
      }
    }
  }
  DecodePdlLc();

  const std::uint32_t m0 = 2U * q;
  const std::uint32_t m1 = m0 + 1U;
  if (split_k == 1U) {
    const auto store_out = [&](std::uint32_t out_idx, float v0, float v1) {
      if (out_idx >= a.outputs) return;
      const float rs = RowScale(a.w, a.first + out_idx);
      if (m0 < a.rows) {
        float v = v0 * rs;
        if (a.c != nullptr) v += a.c[(static_cast<std::uint64_t>(m0) * a.c_stride) + out_idx];
        if (a.relu2) v = v > 0.0f ? v * v : 0.0f;
        a.y[(static_cast<std::uint64_t>(m0) * a.y_stride) + out_idx] = v;
      }
      if (m1 < a.rows) {
        float v = v1 * rs;
        if (a.c != nullptr) v += a.c[(static_cast<std::uint64_t>(m1) * a.c_stride) + out_idx];
        if (a.relu2) v = v > 0.0f ? v * v : 0.0f;
        a.y[(static_cast<std::uint64_t>(m1) * a.y_stride) + out_idx] = v;
      }
    };
    store_out(n0 + g, acc[0], acc[1]);
    store_out(n0 + g + 8U, acc[2], acc[3]);
  } else {
    float* const dst = partials + (static_cast<std::uint64_t>(sp) * a.rows * a.outputs);
    if (n0 + g < a.outputs) {
      if (m0 < a.rows) dst[(static_cast<std::uint64_t>(m0) * a.outputs) + n0 + g] = acc[0];
      if (m1 < a.rows) dst[(static_cast<std::uint64_t>(m1) * a.outputs) + n0 + g] = acc[1];
    }
    if (n0 + g + 8U < a.outputs) {
      if (m0 < a.rows) dst[(static_cast<std::uint64_t>(m0) * a.outputs) + n0 + g + 8U] = acc[2];
      if (m1 < a.rows) dst[(static_cast<std::uint64_t>(m1) * a.outputs) + n0 + g + 8U] = acc[3];
    }
  }
#else
  (void)a;
  (void)partials;
  (void)split_k;
#endif
}

__global__ void __launch_bounds__(256)
    AffineZpMmaReduceKernel(const Args a, const float* partials, std::uint32_t split_k) {
  DecodePdlSync();
  const std::uint32_t idx = (blockIdx.x * blockDim.x) + threadIdx.x;
  const std::uint32_t total = a.rows * a.outputs;
  if (idx >= total) {
    DecodePdlLc();
    return;
  }
  const std::uint32_t m = idx / a.outputs;
  const std::uint32_t n = idx - (m * a.outputs);
  float sum = 0.0f;
  for (std::uint32_t sp = 0U; sp < split_k; ++sp) {
    sum += partials[(static_cast<std::uint64_t>(sp) * total) + idx];
  }
  DecodePdlLc();
  float v = sum * RowScale(a.w, a.first + n);
  if (a.c != nullptr) v += a.c[(static_cast<std::uint64_t>(m) * a.c_stride) + n];
  if (a.relu2) v = v > 0.0f ? v * v : 0.0f;
  a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + n] = v;
}

template <class T, bool kDistinctX>
__global__ void __launch_bounds__(128, 4) AffineZpMmaGlu256Kernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kWarps = 4U;
  constexpr std::uint32_t kThreads = kWarps * 32U;
  constexpr std::uint32_t kTileOut = kWarps * 16U;
  constexpr std::uint32_t kKIter = 256U;
  constexpr std::uint32_t kXStride = (kKIter / 2U) + 2U;
  constexpr std::uint32_t kXInputs = kDistinctX ? 2U : 1U;
  __shared__ std::uint32_t x_smem[2][kXInputs][8][kXStride];

  DecodePdlSync();

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t n0 = (blockIdx.x * kTileOut) + (warp * 16U);
  const std::uint32_t max_o = a.outputs - 1U;
  const std::uint32_t o0 = min(n0 + g, max_o);
  const std::uint32_t o1 = min(n0 + g + 8U, max_o);

  const std::uint32_t rg0 = a.first + o0;
  const std::uint32_t rg1 = a.first + o1;
  const std::uint32_t ru0 = a.first2 + o0;
  const std::uint32_t ru1 = a.first2 + o1;

  const bool has_zp_buf = (a.w.biases != nullptr);
  const std::uint64_t zero_row =
      has_zp_buf ? (((static_cast<std::uint64_t>(a.w.k >> 7U) * 4U) + 7U) / 8U) : 0U;
  const bool f16_scale = (a.w.scale_type & kAffineScaleElement) == 1U;

  const std::uint8_t* const wg0_base = a.w.data + (static_cast<std::uint64_t>(rg0) * a.w.row_bytes);
  const std::uint8_t* const wg1_base = a.w.data + (static_cast<std::uint64_t>(rg1) * a.w.row_bytes);
  const std::uint8_t* const sg0_base =
      a.w.scales + (static_cast<std::uint64_t>(rg0) * a.w.scale_row_bytes);
  const std::uint8_t* const sg1_base =
      a.w.scales + (static_cast<std::uint64_t>(rg1) * a.w.scale_row_bytes);
  const std::uint8_t* const zg0_base =
      has_zp_buf ? (a.w.biases + (static_cast<std::uint64_t>(rg0) * zero_row)) : nullptr;
  const std::uint8_t* const zg1_base =
      has_zp_buf ? (a.w.biases + (static_cast<std::uint64_t>(rg1) * zero_row)) : nullptr;

  const std::uint8_t* const wu0_base =
      a.w2.data + (static_cast<std::uint64_t>(ru0) * a.w2.row_bytes);
  const std::uint8_t* const wu1_base =
      a.w2.data + (static_cast<std::uint64_t>(ru1) * a.w2.row_bytes);
  const std::uint8_t* const su0_base =
      a.w2.scales + (static_cast<std::uint64_t>(ru0) * a.w2.scale_row_bytes);
  const std::uint8_t* const su1_base =
      a.w2.scales + (static_cast<std::uint64_t>(ru1) * a.w2.scale_row_bytes);
  const std::uint8_t* const zu0_base =
      has_zp_buf ? (a.w2.biases + (static_cast<std::uint64_t>(ru0) * zero_row)) : nullptr;
  const std::uint8_t* const zu1_base =
      has_zp_buf ? (a.w2.biases + (static_cast<std::uint64_t>(ru1) * zero_row)) : nullptr;

  const auto decode_scale = [&](std::uint32_t sb) -> float {
    return f16_scale ? __half2float(__ushort_as_half(static_cast<unsigned short>(sb)))
                     : __uint_as_float(sb << 16U);
  };

  const auto load_x_one = [&](int stage, std::uint32_t xin, const float* x_ptr, std::uint32_t k0) {
    constexpr std::uint32_t kGroups8 = kKIter / 8U;
    const std::uint32_t total = a.rows * kGroups8;
    for (std::uint32_t idx = threadIdx.x; idx < total; idx += kThreads) {
      const std::uint32_t m = idx / kGroups8;
      const std::uint32_t g8 = idx - (m * kGroups8);
      const float* const xp = x_ptr + (static_cast<std::uint64_t>(m) * a.x_stride) + k0 + (g8 * 8U);
      const float4 va = *reinterpret_cast<const float4*>(xp);
      const float4 vb = *reinterpret_cast<const float4*>(xp + 4U);
      std::uint32_t* const dst = &x_smem[stage][xin][m][g8 * 4U];
      dst[0] = AffineZpPack2<T>(va.x, vb.x);
      dst[1] = AffineZpPack2<T>(va.y, vb.y);
      dst[2] = AffineZpPack2<T>(va.z, vb.z);
      dst[3] = AffineZpPack2<T>(va.w, vb.w);
    }
  };

  const auto load_x = [&](int stage, std::uint32_t k0) {
    load_x_one(stage, 0U, a.x, k0);
    if constexpr (kDistinctX) {
      load_x_one(stage, 1U, a.x2, k0);
    }
  };

  const auto load_mat = [&](std::uint32_t k0, const std::uint8_t* wb0, const std::uint8_t* wb1,
                            const std::uint8_t* sb0, const std::uint8_t* sb1,
                            const std::uint8_t* zb0, const std::uint8_t* zb1, uint4(&w0)[2],
                            uint4(&w1)[2], float (&sc0)[2], float (&sc1)[2], std::uint32_t (&c0)[2],
                            std::uint32_t (&c1)[2]) {
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      const std::uint32_t ks = k0 + (static_cast<std::uint32_t>(st) * 128U);
      const std::uint64_t off =
          (static_cast<std::uint64_t>(ks) >> 1U) + (static_cast<std::uint64_t>(q) << 4U);
      w0[st] = __ldg(reinterpret_cast<const uint4*>(wb0 + off));
      w1[st] = __ldg(reinterpret_cast<const uint4*>(wb1 + off));
      const std::uint32_t grp = ks >> 7U;
      sc0[st] = decode_scale(__ldg(reinterpret_cast<const std::uint16_t*>(sb0) + grp));
      sc1[st] = decode_scale(__ldg(reinterpret_cast<const std::uint16_t*>(sb1) + grp));
      if (has_zp_buf) {
        const std::uint32_t z0 = __ldg(zb0 + (grp >> 1U));
        const std::uint32_t z1 = __ldg(zb1 + (grp >> 1U));
        const std::uint32_t zp0 = (grp & 1U) != 0U ? ((z0 >> 4U) & 15U) : (z0 & 15U);
        const std::uint32_t zp1 = (grp & 1U) != 0U ? ((z1 >> 4U) & 15U) : (z1 & 15U);
        c0[st] = Element2<T>::kMagic | zp0 | (zp0 << 16U);
        c1[st] = Element2<T>::kMagic | zp1 | (zp1 << 16U);
      } else {
        constexpr std::uint32_t kSymCentre = Element2<T>::kMagic | 8U | (8U << 16U);
        c0[st] = kSymCentre;
        c1[st] = kSymCentre;
      }
    }
  };

  const auto run_mat = [&](int cur, std::uint32_t xin, const uint4(&w0)[2], const uint4(&w1)[2],
                           const float (&sc0)[2], const float (&sc1)[2],
                           const std::uint32_t (&c0)[2], const std::uint32_t (&c1)[2],
                           float (&acc)[4]) {
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0[st].x, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0[st].y, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1[st].x, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1[st].y, h, 4);
          const std::uint32_t af[4] = {CodePair<T>(u0, static_cast<int>(q), c0[st]),
                                       CodePair<T>(v0, static_cast<int>(q), c1[st]),
                                       CodePair<T>(u1, static_cast<int>(q), c0[st]),
                                       CodePair<T>(v1, static_cast<int>(q), c1[st])};
          const std::uint32_t xoff =
              (static_cast<std::uint32_t>(st) * 64U) + (static_cast<std::uint32_t>(h) * 16U) + q;
          const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][xin][g][xoff] : 0U;
          const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][xin][g][xoff + 4U] : 0U;
          Mma<T>(part, af, xb0, xb1);
        }
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0[st].z, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0[st].w, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1[st].z, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1[st].w, h, 4);
          const std::uint32_t af[4] = {CodePair<T>(u0, static_cast<int>(q), c0[st]),
                                       CodePair<T>(v0, static_cast<int>(q), c1[st]),
                                       CodePair<T>(u1, static_cast<int>(q), c0[st]),
                                       CodePair<T>(v1, static_cast<int>(q), c1[st])};
          const std::uint32_t xoff = (static_cast<std::uint32_t>(st) * 64U) +
                                     (static_cast<std::uint32_t>(h) * 16U) + 8U + q;
          const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][xin][g][xoff] : 0U;
          const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][xin][g][xoff + 4U] : 0U;
          Mma<T>(part, af, xb0, xb1);
        }
      }
      acc[0] = fmaf(sc0[st], part[0], acc[0]);
      acc[1] = fmaf(sc0[st], part[1], acc[1]);
      acc[2] = fmaf(sc1[st], part[2], acc[2]);
      acc[3] = fmaf(sc1[st], part[3], acc[3]);
    }
  };

  const std::uint32_t num_iters = a.w.k / kKIter;
  float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  uint4 w0_a[2];
  uint4 w1_a[2];
  float sc0_a[2];
  float sc1_a[2];
  std::uint32_t c0_a[2];
  std::uint32_t c1_a[2];

  load_mat(0U, wg0_base, wg1_base, sg0_base, sg1_base, zg0_base, zg1_base, w0_a, w1_a, sc0_a, sc1_a,
           c0_a, c1_a);
  load_x(0, 0U);
  __syncthreads();

  for (std::uint32_t iter = 0U; iter < num_iters; ++iter) {
    const int cur = static_cast<int>(iter & 1U);
    const int nxt = cur ^ 1;
    uint4 w0_b[2];
    uint4 w1_b[2];
    float sc0_b[2];
    float sc1_b[2];
    std::uint32_t c0_b[2];
    std::uint32_t c1_b[2];

    load_mat(iter * kKIter, wu0_base, wu1_base, su0_base, su1_base, zu0_base, zu1_base, w0_b, w1_b,
             sc0_b, sc1_b, c0_b, c1_b);
    run_mat(cur, 0U, w0_a, w1_a, sc0_a, sc1_a, c0_a, c1_a, acc_g);

    if (iter + 1U < num_iters) {
      load_mat((iter + 1U) * kKIter, wg0_base, wg1_base, sg0_base, sg1_base, zg0_base, zg1_base,
               w0_a, w1_a, sc0_a, sc1_a, c0_a, c1_a);
      load_x(nxt, (iter + 1U) * kKIter);
    }
    run_mat(cur, kDistinctX ? 1U : 0U, w0_b, w1_b, sc0_b, sc1_b, c0_b, c1_b, acc_u);
    if (iter + 1U < num_iters) {
      __syncthreads();
    }
  }
  DecodePdlLc();

  const std::uint32_t m0 = 2U * q;
  const std::uint32_t m1 = m0 + 1U;
  const auto store_glu = [&](std::uint32_t out_idx, float g0, float g1, float u0, float u1) {
    if (out_idx >= a.outputs) return;
    const float rsg = RowScale(a.w, a.first + out_idx);
    const float rsu = RowScale(a.w2, a.first2 + out_idx);
    if (m0 < a.rows) {
      a.y[(static_cast<std::uint64_t>(m0) * a.y_stride) + out_idx] =
          Glu(a.glu, g0 * rsg, u0 * rsu, a.limit, a.up_limit);
    }
    if (m1 < a.rows) {
      a.y[(static_cast<std::uint64_t>(m1) * a.y_stride) + out_idx] =
          Glu(a.glu, g1 * rsg, u1 * rsu, a.limit, a.up_limit);
    }
  };
  store_glu(n0 + g, acc_g[0], acc_g[1], acc_u[0], acc_u[1]);
  store_glu(n0 + g + 8U, acc_g[2], acc_g[3], acc_u[2], acc_u[3]);
#else
  (void)a;
#endif
}

template <class T, std::uint32_t kWarps, bool kMultiX>
__global__ void __launch_bounds__(kWarps * 32U, 4) AffineZpMmaMulti256Kernel(const MultiArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kThreads = kWarps * 32U;
  constexpr std::uint32_t kTileOut = kWarps * 16U;
  constexpr std::uint32_t kKIter = 256U;
  constexpr std::uint32_t kXStride = (kKIter / 2U) + 2U;
  __shared__ std::uint32_t x_smem[2][8][kXStride];

  std::uint32_t tile_off[kMaxMultiProjs + 1];
  tile_off[0] = 0U;
#pragma unroll
  for (std::uint32_t i = 0U; i < kMaxMultiProjs; ++i) {
    tile_off[i + 1] =
        tile_off[i] + (i < a.num_projs ? ((a.outputs[i] + kTileOut - 1U) / kTileOut) : 0U);
  }
  const std::uint32_t tile_n = blockIdx.x;
  if (tile_n >= tile_off[a.num_projs]) return;

  DecodePdlSync();
  std::uint32_t proj = 0U;
#pragma unroll
  for (std::uint32_t i = 1U; i < kMaxMultiProjs; ++i) {
    if (i < a.num_projs && tile_n >= tile_off[i]) proj = i;
  }

  const Operand p = a.w[proj];
  const std::uint32_t first = a.first[proj];
  const std::uint32_t outputs = a.outputs[proj];
  float* const y_base = a.y[proj];
  const std::uint64_t y_stride = a.y_stride[proj];
  const float* const x_proj =
      kMultiX ? (a.x + (static_cast<std::uint64_t>(a.order_idx[proj]) * a.rows * p.k)) : a.x;

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (warp * 16U);
  const std::uint32_t max_o = outputs - 1U;
  const std::uint32_t r0 = first + min(n0 + g, max_o);
  const std::uint32_t r1 = first + min(n0 + g + 8U, max_o);

  const std::uint8_t* const w0_base = p.data + (static_cast<std::uint64_t>(r0) * p.row_bytes);
  const std::uint8_t* const w1_base = p.data + (static_cast<std::uint64_t>(r1) * p.row_bytes);
  const std::uint8_t* const s0_base =
      p.scales + (static_cast<std::uint64_t>(r0) * p.scale_row_bytes);
  const std::uint8_t* const s1_base =
      p.scales + (static_cast<std::uint64_t>(r1) * p.scale_row_bytes);
  const bool has_zp_buf = (p.biases != nullptr);
  const std::uint64_t zero_row =
      has_zp_buf ? (((static_cast<std::uint64_t>(p.k >> 7U) * 4U) + 7U) / 8U) : 0U;
  const std::uint8_t* const z0_base =
      has_zp_buf ? (p.biases + (static_cast<std::uint64_t>(r0) * zero_row)) : nullptr;
  const std::uint8_t* const z1_base =
      has_zp_buf ? (p.biases + (static_cast<std::uint64_t>(r1) * zero_row)) : nullptr;
  const bool f16_scale = (p.scale_type & kAffineScaleElement) == 1U;

  const auto decode_scale = [&](std::uint32_t sb) -> float {
    return f16_scale ? __half2float(__ushort_as_half(static_cast<unsigned short>(sb)))
                     : __uint_as_float(sb << 16U);
  };

  const auto load_x = [&](int stage, std::uint32_t k0) {
    constexpr std::uint32_t kGroups8 = kKIter / 8U;
    const std::uint32_t total = a.rows * kGroups8;
    for (std::uint32_t idx = threadIdx.x; idx < total; idx += kThreads) {
      const std::uint32_t m = idx / kGroups8;
      const std::uint32_t g8 = idx - (m * kGroups8);
      const float* const xp =
          x_proj + (static_cast<std::uint64_t>(m) * a.x_stride) + k0 + (g8 * 8U);
      const float4 va = *reinterpret_cast<const float4*>(xp);
      const float4 vb = *reinterpret_cast<const float4*>(xp + 4U);
      std::uint32_t* const dst = &x_smem[stage][m][g8 * 4U];
      dst[0] = AffineZpPack2<T>(va.x, vb.x);
      dst[1] = AffineZpPack2<T>(va.y, vb.y);
      dst[2] = AffineZpPack2<T>(va.z, vb.z);
      dst[3] = AffineZpPack2<T>(va.w, vb.w);
    }
  };

  const auto load_w = [&](std::uint32_t k0, uint4(&w0)[2], uint4(&w1)[2], float (&sc0)[2],
                          float (&sc1)[2], std::uint32_t (&c0)[2], std::uint32_t (&c1)[2]) {
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      const std::uint32_t ks = k0 + (static_cast<std::uint32_t>(st) * 128U);
      const std::uint64_t off =
          (static_cast<std::uint64_t>(ks) >> 1U) + (static_cast<std::uint64_t>(q) << 4U);
      w0[st] = __ldg(reinterpret_cast<const uint4*>(w0_base + off));
      w1[st] = __ldg(reinterpret_cast<const uint4*>(w1_base + off));
      const std::uint32_t grp = ks >> 7U;
      sc0[st] = decode_scale(__ldg(reinterpret_cast<const std::uint16_t*>(s0_base) + grp));
      sc1[st] = decode_scale(__ldg(reinterpret_cast<const std::uint16_t*>(s1_base) + grp));
      if (has_zp_buf) {
        const std::uint32_t zb0 = __ldg(z0_base + (grp >> 1U));
        const std::uint32_t zb1 = __ldg(z1_base + (grp >> 1U));
        const std::uint32_t zp0 = (grp & 1U) != 0U ? ((zb0 >> 4U) & 15U) : (zb0 & 15U);
        const std::uint32_t zp1 = (grp & 1U) != 0U ? ((zb1 >> 4U) & 15U) : (zb1 & 15U);
        c0[st] = Element2<T>::kMagic | zp0 | (zp0 << 16U);
        c1[st] = Element2<T>::kMagic | zp1 | (zp1 << 16U);
      } else {
        constexpr std::uint32_t kSymCentre = Element2<T>::kMagic | 8U | (8U << 16U);
        c0[st] = kSymCentre;
        c1[st] = kSymCentre;
      }
    }
  };

  const std::uint32_t num_iters = p.k / kKIter;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint4 w0_cur[2];
  uint4 w1_cur[2];
  float sc0_cur[2];
  float sc1_cur[2];
  std::uint32_t c0_cur[2];
  std::uint32_t c1_cur[2];

  load_w(0U, w0_cur, w1_cur, sc0_cur, sc1_cur, c0_cur, c1_cur);
  load_x(0, 0U);
  __syncthreads();

  for (std::uint32_t iter = 0U; iter < num_iters; ++iter) {
    const int cur = static_cast<int>(iter & 1U);
    const int nxt = cur ^ 1;
    uint4 w0_nxt[2];
    uint4 w1_nxt[2];
    float sc0_nxt[2];
    float sc1_nxt[2];
    std::uint32_t c0_nxt[2];
    std::uint32_t c1_nxt[2];
    if (iter + 1U < num_iters) {
      load_w((iter + 1U) * kKIter, w0_nxt, w1_nxt, sc0_nxt, sc1_nxt, c0_nxt, c1_nxt);
      load_x(nxt, (iter + 1U) * kKIter);
    }

#pragma unroll
    for (int st = 0; st < 2; ++st) {
      float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].x, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].y, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].x, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].y, h, 4);
          const std::uint32_t af[4] = {CodePair<T>(u0, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v0, static_cast<int>(q), c1_cur[st]),
                                       CodePair<T>(u1, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v1, static_cast<int>(q), c1_cur[st])};
          const std::uint32_t xoff =
              (static_cast<std::uint32_t>(st) * 64U) + (static_cast<std::uint32_t>(h) * 16U) + q;
          const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
          const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
          Mma<T>(part, af, xb0, xb1);
        }
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].z, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].w, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].z, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].w, h, 4);
          const std::uint32_t af[4] = {CodePair<T>(u0, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v0, static_cast<int>(q), c1_cur[st]),
                                       CodePair<T>(u1, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v1, static_cast<int>(q), c1_cur[st])};
          const std::uint32_t xoff = (static_cast<std::uint32_t>(st) * 64U) +
                                     (static_cast<std::uint32_t>(h) * 16U) + 8U + q;
          const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
          const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
          Mma<T>(part, af, xb0, xb1);
        }
      }
      acc[0] = fmaf(sc0_cur[st], part[0], acc[0]);
      acc[1] = fmaf(sc0_cur[st], part[1], acc[1]);
      acc[2] = fmaf(sc1_cur[st], part[2], acc[2]);
      acc[3] = fmaf(sc1_cur[st], part[3], acc[3]);
    }

    if (iter + 1U < num_iters) {
      __syncthreads();
#pragma unroll
      for (int st = 0; st < 2; ++st) {
        w0_cur[st] = w0_nxt[st];
        w1_cur[st] = w1_nxt[st];
        sc0_cur[st] = sc0_nxt[st];
        sc1_cur[st] = sc1_nxt[st];
        c0_cur[st] = c0_nxt[st];
        c1_cur[st] = c1_nxt[st];
      }
    }
  }
  DecodePdlLc();

  const std::uint32_t m0 = 2U * q;
  const std::uint32_t m1 = m0 + 1U;
  if (n0 + g < outputs) {
    const float rs = RowScale(p, first + n0 + g);
    if (m0 < a.rows) y_base[(static_cast<std::uint64_t>(m0) * y_stride) + n0 + g] = acc[0] * rs;
    if (m1 < a.rows) y_base[(static_cast<std::uint64_t>(m1) * y_stride) + n0 + g] = acc[1] * rs;
  }
  if (n0 + g + 8U < outputs) {
    const float rs = RowScale(p, first + n0 + g + 8U);
    if (m0 < a.rows) {
      y_base[(static_cast<std::uint64_t>(m0) * y_stride) + n0 + g + 8U] = acc[2] * rs;
    }
    if (m1 < a.rows) {
      y_base[(static_cast<std::uint64_t>(m1) * y_stride) + n0 + g + 8U] = acc[3] * rs;
    }
  }
#else
  (void)a;
#endif
}

bool AffineZpMma256WeightFits(const Operand& w) {
  const std::uint8_t elem = w.scale_type & kAffineScaleElement;
  return w.bits == 4U && (w.scale_type & kAffineZeroPoint) != 0U && w.group == 128U &&
         (elem == 1U || elem == 2U) && w.k >= 256U && (w.k % 256U) == 0U &&
         (reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U && (w.row_bytes & 15U) == 0U;
}

template <bool kGlu>
bool TryLaunchAffineZpMmaSmallM(const Args& a, Stream stream) {
  const AffineDevice device = AffineDeviceOf();
  const bool permuted = (a.order != nullptr);
  if (device.arch < 80 || device.arch >= 90 || !device.mma || a.rows < 2U || a.rows > 8U ||
      a.vector_path != VectorPath::kAutoRows || a.outputs == 0U || a.vector_split != 0U ||
      a.vector_cluster != 0U || a.vector_input != 0U || a.vector_mtile != 0U || a.x == nullptr ||
      !AffineZpMma256WeightFits(a.w) || AffineCodes<kGlu>(a) < (2ULL << 20U)) {
    return false;
  }
  if (permuted) {
    if (a.gather_scratch == nullptr ||
        (reinterpret_cast<std::uintptr_t>(a.gather_scratch) & 15U) != 0U) {
      return false;
    }
  } else {
    if ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U) {
      return false;
    }
  }
  bool distinct_x = false;
  if constexpr (kGlu) {
    if (!AffineZpMma256WeightFits(a.w2) || a.w2.k != a.w.k || a.w2.scale_type != a.w.scale_type ||
        (a.w2.biases != nullptr) != (a.w.biases != nullptr) || (a.x2 != nullptr && a.x2 != a.x)) {
      return false;
    }
    if (!permuted) {
      if (a.order2 != nullptr) return false;
    } else if (a.order2 != nullptr && a.order2 != a.order) {
      distinct_x = true;
    }
  }
  Args mat = a;
  if (permuted) {
    if (auto ok = MaterializePermutedInput<kGlu>(mat, stream); !ok) return false;
  }
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool f16_tiles = (mat.w.scale_type & kAffineF16Tiles) != 0U;
  const std::uint32_t n_tiles = Blocks(mat.outputs, 64U);
  if constexpr (kGlu) {
    if (f16_tiles) {
      return distinct_x ? AffineLaunch<128U>(AffineZpMmaGlu256Kernel<__half, true>, dim3(n_tiles),
                                             0U, s, 1U, mat)
                        : AffineLaunch<128U>(AffineZpMmaGlu256Kernel<__half, false>, dim3(n_tiles),
                                             0U, s, 1U, mat);
    }
    return distinct_x ? AffineLaunch<128U>(AffineZpMmaGlu256Kernel<__nv_bfloat16, true>,
                                           dim3(n_tiles), 0U, s, 1U, mat)
                      : AffineLaunch<128U>(AffineZpMmaGlu256Kernel<__nv_bfloat16, false>,
                                           dim3(n_tiles), 0U, s, 1U, mat);
  } else {
    std::uint32_t split_k = 1U;
    const std::uint32_t total_iters = mat.w.k / 256U;
    if (n_tiles < 3U * sms && mat.prepared != nullptr && total_iters >= 4U) {
      std::uint32_t want = ((4U * sms) + n_tiles - 1U) / n_tiles;
      want = std::min(want, std::min(8U, total_iters / 2U));
      const std::uint64_t one_slice =
          static_cast<std::uint64_t>(mat.rows) * mat.outputs * sizeof(float);
      if (one_slice > 0U) {
        const std::uint64_t max_sp = mat.prepared_bytes / one_slice;
        want = static_cast<std::uint32_t>(std::min<std::uint64_t>(want, max_sp));
      } else {
        want = 1U;
      }
      if (want >= 2U) split_k = want;
    }
    auto* const partials = (split_k > 1U) ? static_cast<float*>(mat.prepared) : nullptr;
    const bool ok =
        f16_tiles ? AffineLaunch<128U>(AffineZpMma256Kernel<__half>, dim3(n_tiles, split_k), 0U, s,
                                       1U, mat, partials, split_k)
                  : AffineLaunch<128U>(AffineZpMma256Kernel<__nv_bfloat16>, dim3(n_tiles, split_k),
                                       0U, s, 1U, mat, partials, split_k);
    if (!ok) return false;
    if (split_k > 1U) {
      const std::uint32_t red_blocks = Blocks(mat.rows * mat.outputs, 256U);
      return AffineLaunch<256U>(AffineZpMmaReduceKernel, dim3(red_blocks), 0U, s, 1U, mat, partials,
                                split_k);
    }
    return true;
  }
}

bool TryLaunchAffineZpMmaMulti(const MultiArgs& a, const AffineDevice& device, cudaStream_t s) {
  if (device.arch < 80 || device.arch >= 90 || !device.mma || a.rows < 2U || a.rows > 8U ||
      a.x == nullptr) {
    return false;
  }
  if (!a.permuted &&
      ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U)) {
    return false;
  }
  std::uint64_t total_codes = 0U;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!AffineZpMma256WeightFits(a.w[i]) || a.w[i].k != a.w[0].k ||
        a.w[i].scale_type != a.w[0].scale_type ||
        (a.w[i].biases != nullptr) != (a.w[0].biases != nullptr) || a.outputs[i] == 0U) {
      return false;
    }
    if (a.permuted && a.w[i].input_order == nullptr) return false;
    total_codes += (static_cast<std::uint64_t>(a.outputs[i]) * a.w[0].k) / 2U;
  }
  if (total_codes < (2ULL << 20U)) return false;
  MultiArgs mat = a;
  bool multi_x = false;
  if (a.permuted) {
    if (a.num_orders == 0U || a.num_orders > kMaxMultiProjs) return false;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      if (a.w[i].input_order == nullptr || a.order_idx[i] >= a.num_orders) return false;
    }
    const std::uint64_t row_elems = static_cast<std::uint64_t>(a.rows) * a.w[0].k;
    if (a.num_orders == 1U) {
      if (a.gather_scratch == nullptr ||
          (reinterpret_cast<std::uintptr_t>(a.gather_scratch) & 15U) != 0U) {
        return false;
      }
      if (auto ok = LaunchGatherColumns({.order = a.w[0].input_order,
                                         .k = a.w[0].k,
                                         .x = a.x,
                                         .rows = a.rows,
                                         .x_stride = a.x_stride,
                                         .out = a.gather_scratch},
                                        s);
          !ok) {
        return false;
      }
      mat.x = a.gather_scratch;
      mat.x_stride = a.w[0].k;
      mat.permuted = false;
    } else {
      const std::uint64_t need_bytes =
          static_cast<std::uint64_t>(a.num_orders) * row_elems * sizeof(float);
      if (a.prepared == nullptr || a.prepared_bytes < need_bytes ||
          (reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) != 0U) {
        return false;
      }
      auto* const dst_base = static_cast<float*>(a.prepared);
      bool done[kMaxMultiProjs] = {};
      for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
        const std::uint32_t u = a.order_idx[i];
        if (done[u]) continue;
        done[u] = true;
        if (auto ok = LaunchGatherColumns({.order = a.w[i].input_order,
                                           .k = a.w[0].k,
                                           .x = a.x,
                                           .rows = a.rows,
                                           .x_stride = a.x_stride,
                                           .out = dst_base + (u * row_elems)},
                                          s);
            !ok) {
          return false;
        }
      }
      mat.x = dst_base;
      mat.x_stride = a.w[0].k;
      mat.permuted = false;
      multi_x = true;
    }
  }
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  const bool f16_tiles = (mat.w[0].scale_type & kAffineF16Tiles) != 0U;
  auto count_tiles = [&](std::uint32_t tile_out) {
    std::uint32_t total = 0U;
    for (std::uint32_t i = 0U; i < mat.num_projs; ++i) {
      total += (mat.outputs[i] + tile_out - 1U) / tile_out;
    }
    return total;
  };
  const std::uint32_t t2 = count_tiles(32U);
  if (t2 >= 2U * sms) {
    if (f16_tiles) {
      return multi_x ? AffineLaunch<64U>(AffineZpMmaMulti256Kernel<__half, 2U, true>, dim3(t2), 0U,
                                         s, 1U, mat)
                     : AffineLaunch<64U>(AffineZpMmaMulti256Kernel<__half, 2U, false>, dim3(t2), 0U,
                                         s, 1U, mat);
    }
    return multi_x ? AffineLaunch<64U>(AffineZpMmaMulti256Kernel<__nv_bfloat16, 2U, true>, dim3(t2),
                                       0U, s, 1U, mat)
                   : AffineLaunch<64U>(AffineZpMmaMulti256Kernel<__nv_bfloat16, 2U, false>,
                                       dim3(t2), 0U, s, 1U, mat);
  }
  const std::uint32_t t1 = count_tiles(16U);
  if (f16_tiles) {
    return multi_x ? AffineLaunch<32U>(AffineZpMmaMulti256Kernel<__half, 1U, true>, dim3(t1), 0U, s,
                                       1U, mat)
                   : AffineLaunch<32U>(AffineZpMmaMulti256Kernel<__half, 1U, false>, dim3(t1), 0U,
                                       s, 1U, mat);
  }
  return multi_x ? AffineLaunch<32U>(AffineZpMmaMulti256Kernel<__nv_bfloat16, 1U, true>, dim3(t1),
                                     0U, s, 1U, mat)
                 : AffineLaunch<32U>(AffineZpMmaMulti256Kernel<__nv_bfloat16, 1U, false>, dim3(t1),
                                     0U, s, 1U, mat);
}

__device__ __forceinline__ float AffineSum8Bf16(uint4 v) {
  const float s0 = __uint_as_float(v.x << 16U) + __uint_as_float(v.x & ~0xFFFFU);
  const float s1 = __uint_as_float(v.y << 16U) + __uint_as_float(v.y & ~0xFFFFU);
  const float s2 = __uint_as_float(v.z << 16U) + __uint_as_float(v.z & ~0xFFFFU);
  const float s3 = __uint_as_float(v.w << 16U) + __uint_as_float(v.w & ~0xFFFFU);
  return (s0 + s1) + (s2 + s3);
}

// W26A: single-launch M=2..4 direct-register 4-bit BF16-offset affine kernel.
// Uses 8-lane sub-warps (512 weights/pass = 256 B contiguous weight burst, 0 tail on
// K multiples of 512 like 2560/6144), double-buffered XOR-swizzled SMEM (8.5 KiB for
// M=4 with precomputed x_sum), 1 sync/iter, dynamic kWarps (1/2/4) for small-N SM
// saturation, and kOuts=1 to halve register pressure (6-8 CTAs/SM, STACK:0).
template <std::uint32_t kM, bool kGlu, bool kGrp32, std::uint32_t kWarps>
__global__ void __launch_bounds__(kWarps * 32U, (kGlu ? 4 : (kWarps == 2U ? 8 : 6)))
    AffineBf16OffsetMnVec256Kernel(const Args a) {
  constexpr std::uint32_t kSubWarpsPerWarp = 4U;
  constexpr std::uint32_t kRowsPerCta = kWarps * kSubWarpsPerWarp;
  constexpr std::uint32_t kRows = kGlu ? 2U : 1U;
  using Sb = AffineM1Sb<kGrp32>;
  __shared__ uint4 x_smem[2][kM][8][8];
  __shared__ float x_sum_smem[2][kM][16];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t out = (blockIdx.x * kRowsPerCta) + sub_id;
  const bool active = out < a.outputs;

  const std::uint32_t base_r0 = active ? (a.first + out) : 0U;
  const std::uint8_t* const w0_base =
      a.w.data + (static_cast<std::uint64_t>(base_r0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint32_t base_r1 = (kGlu && active) ? (a.first2 + out) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(base_r1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;

  // Coherent scale/bias loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK
  // (RE-069).
  const auto load_w = [&](std::uint32_t g, AffineVec256(&wc)[kRows], Sb(&sb)[kRows]) {
    const std::uint64_t code_off = static_cast<std::uint64_t>(g) << 5U;
    const std::uint64_t sb_off = static_cast<std::uint64_t>(g) << (kGrp32 ? 2U : 1U);
    wc[0] = LoadAffine256NoAlloc(w0_base + code_off);
    if constexpr (kGrp32) {
      sb[0].s = *reinterpret_cast<const std::uint32_t*>(s0_base + sb_off);
      sb[0].b = *reinterpret_cast<const std::uint32_t*>(b0_base + sb_off);
    } else {
      const std::uint16_t s16 = *reinterpret_cast<const std::uint16_t*>(s0_base + sb_off);
      const std::uint16_t b16 = *reinterpret_cast<const std::uint16_t*>(b0_base + sb_off);
      sb[0].sb = static_cast<std::uint32_t>(s16) | (static_cast<std::uint32_t>(b16) << 16U);
    }
    if constexpr (kGlu) {
      wc[1] = LoadAffine256NoAlloc(w1_base + code_off);
      if constexpr (kGrp32) {
        sb[1].s = *reinterpret_cast<const std::uint32_t*>(s1_base + sb_off);
        sb[1].b = *reinterpret_cast<const std::uint32_t*>(b1_base + sb_off);
      } else {
        const std::uint16_t s16 = *reinterpret_cast<const std::uint16_t*>(s1_base + sb_off);
        const std::uint16_t b16 = *reinterpret_cast<const std::uint16_t*>(b1_base + sb_off);
        sb[1].sb = static_cast<std::uint32_t>(s16) | (static_cast<std::uint32_t>(b16) << 16U);
      }
    }
  };

  const std::uint32_t num_grps = a.w.k >> 6U;
  const std::uint32_t full_iters = num_grps >> 3U;
  const std::uint32_t tail = num_grps & 7U;

  if (active && (full_iters != 0U || sub_lane < tail) && (sub_lane & 3U) == 0U) {
    const std::uint64_t code_off = static_cast<std::uint64_t>(sub_lane) << 5U;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(w0_base + code_off));
    if (sub_lane == 0U) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(s0_base));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(b0_base));
    }
    if constexpr (kGlu) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w1_base + code_off));
      if (sub_lane == 0U) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(s1_base));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(b1_base));
      }
    }
  }
  DecodePdlSync();
  AffineVec256 wc_cur[kRows];
  Sb sb_cur[kRows];
  if (active && (full_iters != 0U || sub_lane < tail)) {
    load_w(sub_lane, wc_cur, sb_cur);
  }

  const auto sync_cta = [&]() {
    if constexpr (kWarps == 1U) {
      __syncwarp();
    } else {
      __syncthreads();
    }
  };

  const auto load_x_stage = [&](std::uint32_t buf, std::uint32_t base_grp,
                                std::uint32_t valid_grps) {
    if constexpr (kWarps == 4U) {
      const std::uint32_t m_off = tid >> 6U;
      const std::uint32_t idx = tid & 63U;
      const std::uint32_t grp = idx >> 3U;
      const std::uint32_t vec = idx & 7U;
#pragma unroll
      for (std::uint32_t m0 = 0U; m0 < kM; m0 += 2U) {
        const std::uint32_t m = m0 + m_off;
        float s8 = 0.0f;
        if (m < kM && grp < valid_grps) {
          const auto* const x_base =
              reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                              (static_cast<std::uint64_t>(base_grp) << 6U));
          const float4 va = x_base[2U * idx];
          const float4 vb = x_base[(2U * idx) + 1U];
          const uint4 xv = make_uint4(decode::PackPair<__nv_bfloat16>(va.x, va.y),
                                      decode::PackPair<__nv_bfloat16>(va.z, va.w),
                                      decode::PackPair<__nv_bfloat16>(vb.x, vb.y),
                                      decode::PackPair<__nv_bfloat16>(vb.z, vb.w));
          x_smem[buf][m][grp][vec ^ grp] = xv;
          s8 = AffineSum8Bf16(xv);
        }
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
        if (m < kM && grp < valid_grps && (vec & 3U) == 0U) {
          x_sum_smem[buf][m][(grp << 1U) + (vec >> 2U)] = s8;
        }
      }
    } else if constexpr (kWarps == 2U) {
      const std::uint32_t idx = tid;
      const std::uint32_t grp = idx >> 3U;
      const std::uint32_t vec = idx & 7U;
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        float s8 = 0.0f;
        if (grp < valid_grps) {
          const auto* const x_base =
              reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                              (static_cast<std::uint64_t>(base_grp) << 6U));
          const float4 va = x_base[2U * idx];
          const float4 vb = x_base[(2U * idx) + 1U];
          const uint4 xv = make_uint4(decode::PackPair<__nv_bfloat16>(va.x, va.y),
                                      decode::PackPair<__nv_bfloat16>(va.z, va.w),
                                      decode::PackPair<__nv_bfloat16>(vb.x, vb.y),
                                      decode::PackPair<__nv_bfloat16>(vb.z, vb.w));
          x_smem[buf][m][grp][vec ^ grp] = xv;
          s8 = AffineSum8Bf16(xv);
        }
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
        if (grp < valid_grps && (vec & 3U) == 0U) {
          x_sum_smem[buf][m][(grp << 1U) + (vec >> 2U)] = s8;
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        const auto* const x_base =
            reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                            (static_cast<std::uint64_t>(base_grp) << 6U));
#pragma unroll
        for (std::uint32_t h = 0U; h < 2U; ++h) {
          const std::uint32_t idx = (h << 5U) + tid;
          const std::uint32_t grp = idx >> 3U;
          const std::uint32_t vec = idx & 7U;
          float s8 = 0.0f;
          if (grp < valid_grps) {
            const float4 va = x_base[2U * idx];
            const float4 vb = x_base[(2U * idx) + 1U];
            const uint4 xv = make_uint4(decode::PackPair<__nv_bfloat16>(va.x, va.y),
                                        decode::PackPair<__nv_bfloat16>(va.z, va.w),
                                        decode::PackPair<__nv_bfloat16>(vb.x, vb.y),
                                        decode::PackPair<__nv_bfloat16>(vb.z, vb.w));
            x_smem[buf][m][grp][vec ^ grp] = xv;
            s8 = AffineSum8Bf16(xv);
          }
          s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
          s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
          if (grp < valid_grps && (vec & 3U) == 0U) {
            x_sum_smem[buf][m][(grp << 1U) + (vec >> 2U)] = s8;
          }
        }
      }
    }
  };

  const auto compute_half = [&](std::uint32_t buf, int q_base, bool hi,
                                const AffineVec256(&wc)[kRows], const Sb(&sb)[kRows],
                                float (&acc)[kM][kRows]) {
    float qd[kM][kRows];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd[m][r] = 0.0f;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 p0[kRows], p1[kRows], p2[kRows], p3[kRows];
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const uint4 wv = hi ? wc[r].hi : wc[r].lo;
        const std::uint32_t word = (q == 0) ? wv.x : (q == 1) ? wv.y : (q == 2) ? wv.z : wv.w;
        p0[r] = AffineUnpack2F16(word);
        p1[r] = AffineUnpack2F16(word >> 4U);
        p2[r] = AffineUnpack2F16(word >> 8U);
        p3[r] = AffineUnpack2F16(word >> 12U);
      }
      const std::uint32_t swz = (static_cast<std::uint32_t>(q_base + q)) ^ sub_lane;
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        const uint4 xv = x_smem[buf][m][sub_lane][swz];
        const float4 xa =
            make_float4(__uint_as_float(xv.x << 16U), __uint_as_float(xv.x & ~0xFFFFU),
                        __uint_as_float(xv.y << 16U), __uint_as_float(xv.y & ~0xFFFFU));
        const float4 xb =
            make_float4(__uint_as_float(xv.z << 16U), __uint_as_float(xv.z & ~0xFFFFU),
                        __uint_as_float(xv.w << 16U), __uint_as_float(xv.w & ~0xFFFFU));
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          float s0 = fmaf(p0[r].x, xa.x, 0.0f);
          float s1 = fmaf(p0[r].y, xb.x, 0.0f);
          s0 = fmaf(p1[r].x, xa.y, s0);
          s1 = fmaf(p1[r].y, xb.y, s1);
          s0 = fmaf(p2[r].x, xa.z, s0);
          s1 = fmaf(p2[r].y, xb.z, s1);
          s0 = fmaf(p3[r].x, xa.w, s0);
          s1 = fmaf(p3[r].y, xb.w, s1);
          qd[m][r] += s0 + s1;
        }
      }
    }
    const std::uint32_t sum_idx = (sub_lane << 1U) + (hi ? 1U : 0U);
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      float sv;
      float bv;
      if constexpr (kGrp32) {
        sv = hi ? __uint_as_float(sb[r].s & ~0xFFFFU) : __uint_as_float(sb[r].s << 16U);
        bv = hi ? __uint_as_float(sb[r].b & ~0xFFFFU) : __uint_as_float(sb[r].b << 16U);
      } else {
        sv = __uint_as_float(sb[r].sb << 16U);
        bv = __uint_as_float(sb[r].sb & ~0xFFFFU);
      }
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        acc[m][r] = fmaf(sv, qd[m][r], fmaf(bv, x_sum_smem[buf][m][sum_idx], acc[m][r]));
      }
    }
  };

  float acc[kM][kRows];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m)
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) acc[m][r] = 0.0f;

  load_x_stage(0U, 0U, (full_iters != 0U) ? 8U : tail);
  sync_cta();
  if (full_iters == 0U) {
    if (active && sub_lane < tail) {
      compute_half(0U, 0, false, wc_cur, sb_cur, acc);
      compute_half(0U, 4, true, wc_cur, sb_cur, acc);
    }
  } else {
    std::uint32_t buf = 0U;
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      const std::uint32_t nxt_buf = buf ^ 1U;
      const bool has_nxt = (iter + 1U < full_iters) || (tail != 0U);
      AffineVec256 wc_nxt[kRows];
      Sb sb_nxt[kRows];
      if (iter + 1U < full_iters) {
        if (active) load_w(((iter + 1U) << 3U) + sub_lane, wc_nxt, sb_nxt);
      } else if (tail != 0U) {
        if (active && sub_lane < tail) load_w((full_iters << 3U) + sub_lane, wc_nxt, sb_nxt);
      }
      if (has_nxt) {
        load_x_stage(nxt_buf, (iter + 1U) << 3U, (iter + 1U < full_iters) ? 8U : tail);
      }
      if (active) {
        compute_half(buf, 0, false, wc_cur, sb_cur, acc);
        compute_half(buf, 4, true, wc_cur, sb_cur, acc);
      }
      if (has_nxt) {
        sync_cta();
        buf = nxt_buf;
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          wc_cur[r] = wc_nxt[r];
          sb_cur[r] = sb_nxt[r];
        }
      }
    }
    if (tail != 0U && active && sub_lane < tail) {
      compute_half(buf, 0, false, wc_cur, sb_cur, acc);
      compute_half(buf, 4, true, wc_cur, sb_cur, acc);
    }
  }
  DecodePdlLc();

#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      acc[m][r] += __shfl_down_sync(0xFFFFFFFFU, acc[m][r], 4, 8);
      acc[m][r] += __shfl_down_sync(0xFFFFFFFFU, acc[m][r], 2, 8);
      acc[m][r] += __shfl_down_sync(0xFFFFFFFFU, acc[m][r], 1, 8);
    }
    if (active && sub_lane == 0U) {
      const std::uint64_t y_row = static_cast<std::uint64_t>(m) * a.y_stride;
      const std::uint64_t c_row = static_cast<std::uint64_t>(m) * a.c_stride;
      if constexpr (kGlu) {
        const float g = acc[m][0] * RowScale(a.w, a.first + out);
        const float u = acc[m][1] * RowScale(a.w2, a.first2 + out);
        a.y[y_row + out] = Glu(a.glu, g, u, a.limit, a.up_limit);
      } else {
        float v = acc[m][0] * RowScale(a.w, a.first + out);
        if (a.c != nullptr) v += a.c[c_row + out];
        a.y[y_row + out] = v;
      }
    }
  }
}

// Zero-SMEM, zero-__syncthreads() streaming warp GEMM for 8-bit MLX BF16-offset
// affine weights (group=32 or 64, M=2..8). Loads each 8-bit weight uint4 and
// BF16 scale/bias once, unpacks once, and accumulates across all M input rows
// in registers.
template <std::uint32_t kM, bool kDynamicM, bool kGlu, bool kGrp32, std::uint32_t kOuts,
          std::uint32_t kLanesPerRow>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, 4)
    AffineBf16OffsetMnBit8StreamKernel(const Args a) {
  static_assert(kLanesPerRow == 16U || kLanesPerRow == 32U);
  static_assert(kM >= 2U && kM <= 8U);
  constexpr std::uint32_t kRows = kGlu ? (kOuts * 2U) : kOuts;
  constexpr std::uint32_t kSubWarpsPerCta = (kAffineM1Warps * 32U) / kLanesPerRow;
  constexpr std::uint32_t kGrpChunkShift = kGrp32 ? 1U : 2U;
  const std::uint32_t active_m = kDynamicM ? a.rows : kM;

  const std::uint32_t sub_warp = threadIdx.x / kLanesPerRow;
  const std::uint32_t sub_lane = threadIdx.x & (kLanesPerRow - 1U);
  const std::uint32_t n0 = ((blockIdx.x * kSubWarpsPerCta) + sub_warp) * kOuts;
  const bool active = (n0 < a.outputs);
  const std::uint32_t max_o = active ? (a.outputs - 1U - n0) : 0U;

  const std::uint32_t base_r0 = active ? (a.first + n0) : 0U;
  const std::uint8_t* const w0_base =
      a.w.data + (static_cast<std::uint64_t>(base_r0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint32_t base_r1 = (kGlu && active) ? (a.first2 + n0) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(base_r1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;

  const std::uint32_t chunks = a.w.k >> 4U;
  const std::uint32_t full_iters = chunks / kLanesPerRow;
  const std::uint32_t tail = chunks & (kLanesPerRow - 1U);

  // Coherent scale/bias loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK
  // (RE-069).
  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], std::uint32_t (&sb)[kRows]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t g = c >> kGrpChunkShift;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        const std::uint64_t woff0 = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff;
        const std::uint64_t woff1 = (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_coff;
        const std::uint64_t soff0 = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        const std::uint64_t soff1 = static_cast<std::uint64_t>(ro) * a.w2.scale_row_bytes;
        wc[o * 2U] = LoadAffine128NoAlloc(w0_base + woff0);
        wc[(o * 2U) + 1U] = LoadAffine128NoAlloc(w1_base + woff1);
        const std::uint32_t sg = reinterpret_cast<const std::uint16_t*>(s0_base + soff0)[g];
        const std::uint32_t bg = reinterpret_cast<const std::uint16_t*>(b0_base + soff0)[g];
        const std::uint32_t su = reinterpret_cast<const std::uint16_t*>(s1_base + soff1)[g];
        const std::uint32_t bu = reinterpret_cast<const std::uint16_t*>(b1_base + soff1)[g];
        sb[o * 2U] = sg | (bg << 16U);
        sb[(o * 2U) + 1U] = su | (bu << 16U);
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff;
        const std::uint64_t soff = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        wc[r] = LoadAffine128NoAlloc(w0_base + woff);
        const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s0_base + soff)[g];
        const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b0_base + soff)[g];
        sb[r] = sv | (bv << 16U);
      }
    }
  };

  const auto compute_step = [&](std::uint32_t c, const uint4(&wc)[kRows],
                                const std::uint32_t (&sb)[kRows], float (&acc)[kM][kRows]) {
    const std::uint64_t x_coff = static_cast<std::uint64_t>(c) << 4U;
    float sx[kM];
    float qd[kM][kRows];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      sx[m] = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd[m][r] = 0.0f;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 p02[kRows];
      float2 p13[kRows];
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        p02[r] = AffineUnpack2F16U8(word);
        p13[r] = AffineUnpack2F16U8(word >> 8U);
      }
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        if (!kDynamicM || m < active_m) {
          const float4 xv = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(m) * a.x_stride) + x_coff)[q];
          sx[m] += (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
          for (std::uint32_t r = 0U; r < kRows; ++r) {
            float s0 = fmaf(p02[r].x, xv.x, 0.0f);
            float s1 = fmaf(p13[r].x, xv.y, 0.0f);
            s0 = fmaf(p02[r].y, xv.z, s0);
            s1 = fmaf(p13[r].y, xv.w, s1);
            qd[m][r] += s0 + s1;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        if (!kDynamicM || m < active_m) {
          acc[m][r] = fmaf(sv, qd[m][r], fmaf(bv, sx[m], acc[m][r]));
        }
      }
    }
  };

  if (active && (full_iters > 0U || sub_lane < tail) && (sub_lane & 7U) == 0U) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(sub_lane) << 4U;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w1_base + (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_coff));
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff));
      }
    }
  }
  DecodePdlSync();

  float acc[kM][kRows];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) acc[m][r] = 0.0f;
  }

  if (active) {
    if constexpr (kM * kRows >= 8U) {
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc[kRows];
        std::uint32_t sb[kRows];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
      if (tail != 0U && sub_lane < tail) {
        const std::uint32_t cur_c = (full_iters * kLanesPerRow) + sub_lane;
        uint4 wc[kRows];
        std::uint32_t sb[kRows];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
    } else if (full_iters == 0U) {
      if (sub_lane < tail) {
        uint4 wc[kRows];
        std::uint32_t sb[kRows];
        load_w(sub_lane, wc, sb);
        compute_step(sub_lane, wc, sb, acc);
      }
    } else {
      uint4 wc_cur[kRows];
      std::uint32_t sb_cur[kRows];
      load_w(sub_lane, wc_cur, sb_cur);
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc_nxt[kRows];
        std::uint32_t sb_nxt[kRows];
        if (iter + 1U < full_iters) {
          load_w(((iter + 1U) * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        } else if (tail != 0U && sub_lane < tail) {
          load_w((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        }
        compute_step(cur_c, wc_cur, sb_cur, acc);
        if (iter + 1U < full_iters) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kRows; ++r) {
            wc_cur[r] = wc_nxt[r];
            sb_cur[r] = sb_nxt[r];
          }
        } else if (tail != 0U && sub_lane < tail) {
          compute_step((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

#pragma unroll
  for (int offset = static_cast<int>(kLanesPerRow / 2U); offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      if (!kDynamicM || m < active_m) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          acc[m][r] +=
              __shfl_down_sync(0xFFFFFFFFU, acc[m][r], offset, static_cast<int>(kLanesPerRow));
        }
      }
    }
  }
  if (active && sub_lane == 0U) {
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t n = n0 + o;
        if (n < a.outputs) {
          const float rsg = RowScale(a.w, a.first + n);
          const float rsu = RowScale(a.w2, a.first2 + n);
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            if (!kDynamicM || m < active_m) {
              const std::uint64_t y_row = static_cast<std::uint64_t>(m) * a.y_stride;
              a.y[y_row + n] = Glu(a.glu, acc[m][o * 2U] * rsg, acc[m][(o * 2U) + 1U] * rsu,
                                   a.limit, a.up_limit);
            }
          }
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t n = n0 + r;
        if (n < a.outputs) {
          const float rs = RowScale(a.w, a.first + n);
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            if (!kDynamicM || m < active_m) {
              const std::uint64_t y_row = static_cast<std::uint64_t>(m) * a.y_stride;
              const std::uint64_t c_row = static_cast<std::uint64_t>(m) * a.c_stride;
              float v = acc[m][r] * rs;
              if (a.c != nullptr) v += a.c[c_row + n];
              a.y[y_row + n] = v;
            }
          }
        }
      }
    }
  }
}

// Zero-memset, zero-atomic, full-PDL intra-CTA Warp-K-Reduce GEMM for small-
// and medium-N 8-bit MLX BF16-offset affine projections (M=2..8).
template <std::uint32_t kM, bool kDynamicM, bool kGlu, bool kGrp32, std::uint32_t kWarps>
__global__ void __launch_bounds__(kWarps * 32U, kWarps == 8U ? 2 : 4)
    AffineBf16OffsetMnBit8WarpKReduceKernel(const Args a) {
  static_assert(kWarps == 4U || kWarps == 8U);
  static_assert(kM >= 2U && kM <= 8U);
  constexpr std::uint32_t kGrpChunkShift = kGrp32 ? 1U : 2U;
  constexpr std::uint32_t kRows = kGlu ? 2U : 1U;
  const std::uint32_t active_m = kDynamicM ? a.rows : kM;
  __shared__ float warp_sums[kM][kRows][kWarps];

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n = blockIdx.x;
  if (n >= a.outputs) return;

  const std::uint32_t total_chunks = a.w.k >> 4U;
  const std::uint32_t total_steps = total_chunks >> 5U;
  const std::uint32_t tail = total_chunks & 31U;
  const std::uint32_t step_begin = (warp * total_steps) / kWarps;
  const std::uint32_t step_end = ((warp + 1U) * total_steps) / kWarps;
  const bool do_tail = (warp + 1U == kWarps) && (tail != 0U);

  const std::uint32_t row0 = a.first + n;
  const std::uint8_t* const w0_base = a.w.data + (static_cast<std::uint64_t>(row0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(row0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(row0) * a.w.scale_row_bytes);
  const std::uint32_t row1 = kGlu ? (a.first2 + n) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(row1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(row1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(row1) * a.w2.scale_row_bytes)) : nullptr;

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], std::uint32_t (&sb)[kRows]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t g = c >> kGrpChunkShift;
    wc[0] = LoadAffine128NoAlloc(w0_base + w_coff);
    const std::uint32_t sv0 = reinterpret_cast<const std::uint16_t*>(s0_base)[g];
    const std::uint32_t bv0 = reinterpret_cast<const std::uint16_t*>(b0_base)[g];
    sb[0] = sv0 | (bv0 << 16U);
    if constexpr (kGlu) {
      wc[1] = LoadAffine128NoAlloc(w1_base + w_coff);
      const std::uint32_t sv1 = reinterpret_cast<const std::uint16_t*>(s1_base)[g];
      const std::uint32_t bv1 = reinterpret_cast<const std::uint16_t*>(b1_base)[g];
      sb[1] = sv1 | (bv1 << 16U);
    }
  };

  const auto compute_step = [&](std::uint32_t c, const uint4(&wc)[kRows],
                                const std::uint32_t (&sb)[kRows], float (&acc)[kM][kRows]) {
    const std::uint64_t x_coff = static_cast<std::uint64_t>(c) << 4U;
    float sx[kM];
    float qd[kM][kRows];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      sx[m] = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd[m][r] = 0.0f;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 p02[kRows];
      float2 p13[kRows];
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        p02[r] = AffineUnpack2F16U8(word);
        p13[r] = AffineUnpack2F16U8(word >> 8U);
      }
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        if (!kDynamicM || m < active_m) {
          const float4 xv = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(m) * a.x_stride) + x_coff)[q];
          sx[m] += (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
          for (std::uint32_t r = 0U; r < kRows; ++r) {
            float s0 = fmaf(p02[r].x, xv.x, 0.0f);
            float s1 = fmaf(p13[r].x, xv.y, 0.0f);
            s0 = fmaf(p02[r].y, xv.z, s0);
            s1 = fmaf(p13[r].y, xv.w, s1);
            qd[m][r] += s0 + s1;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        if (!kDynamicM || m < active_m) {
          acc[m][r] = fmaf(sv, qd[m][r], fmaf(bv, sx[m], acc[m][r]));
        }
      }
    }
  };

  if (step_begin < step_end && (lane & 7U) == 0U) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>((step_begin << 5U) + lane) << 4U;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(w0_base + w_coff));
    if constexpr (kGlu) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w1_base + w_coff));
    }
  }
  DecodePdlSync();

  float acc[kM][kRows];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) acc[m][r] = 0.0f;
  }

  if constexpr (kM * kRows >= 8U) {
    for (std::uint32_t step = step_begin; step < step_end; ++step) {
      const std::uint32_t cur_c = (step << 5U) + lane;
      uint4 wc[kRows];
      std::uint32_t sb[kRows];
      load_w(cur_c, wc, sb);
      compute_step(cur_c, wc, sb, acc);
    }
    if (do_tail && lane < tail) {
      const std::uint32_t cur_c = (total_steps << 5U) + lane;
      uint4 wc[kRows];
      std::uint32_t sb[kRows];
      load_w(cur_c, wc, sb);
      compute_step(cur_c, wc, sb, acc);
    }
  } else if (step_begin < step_end) {
    uint4 wc_cur[kRows];
    std::uint32_t sb_cur[kRows];
    load_w((step_begin << 5U) + lane, wc_cur, sb_cur);
    for (std::uint32_t step = step_begin; step < step_end; ++step) {
      const std::uint32_t cur_c = (step << 5U) + lane;
      uint4 wc_nxt[kRows];
      std::uint32_t sb_nxt[kRows];
      if (step + 1U < step_end) {
        load_w(((step + 1U) << 5U) + lane, wc_nxt, sb_nxt);
      } else if (do_tail && lane < tail) {
        load_w((total_steps << 5U) + lane, wc_nxt, sb_nxt);
      }
      compute_step(cur_c, wc_cur, sb_cur, acc);
      if (step + 1U < step_end) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          wc_cur[r] = wc_nxt[r];
          sb_cur[r] = sb_nxt[r];
        }
      } else if (do_tail && lane < tail) {
        compute_step((total_steps << 5U) + lane, wc_nxt, sb_nxt, acc);
      }
    }
  } else if (do_tail && lane < tail) {
    uint4 wc[kRows];
    std::uint32_t sb[kRows];
    load_w((total_steps << 5U) + lane, wc, sb);
    compute_step((total_steps << 5U) + lane, wc, sb, acc);
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      if (!kDynamicM || m < active_m) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          acc[m][r] += __shfl_down_sync(0xFFFFFFFFU, acc[m][r], offset);
        }
      }
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      if (!kDynamicM || m < active_m) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          warp_sums[m][r][warp] = acc[m][r];
        }
      }
    }
  }
  __syncthreads();
  DecodePdlLc();

  if (threadIdx.x < active_m) {
    const std::uint32_t m = threadIdx.x;
    const std::uint64_t y_row = static_cast<std::uint64_t>(m) * a.y_stride;
    const std::uint64_t c_row = static_cast<std::uint64_t>(m) * a.c_stride;
    float total0 = 0.0f;
#pragma unroll
    for (std::uint32_t w = 0U; w < kWarps; ++w) total0 += warp_sums[m][0][w];
    if constexpr (kGlu) {
      float total1 = 0.0f;
#pragma unroll
      for (std::uint32_t w = 0U; w < kWarps; ++w) total1 += warp_sums[m][1][w];
      const float g = total0 * RowScale(a.w, a.first + n);
      const float u = total1 * RowScale(a.w2, a.first2 + n);
      a.y[y_row + n] = Glu(a.glu, g, u, a.limit, a.up_limit);
    } else {
      float v = total0 * RowScale(a.w, a.first + n);
      if (a.c != nullptr) v += a.c[c_row + n];
      a.y[y_row + n] = v;
    }
  }
}

template <std::uint32_t kM, bool kDynamicM, bool kGlu>
bool LaunchAffineBf16OffsetMnBit8(const Args& a, bool use_g64, std::uint32_t sms, cudaStream_t s) {
  const auto launch_stream = [&]<std::uint32_t kOuts, std::uint32_t kLanes>() -> bool {
    constexpr std::uint32_t kSubWarps = (kAffineM1Warps * 32U) / kLanes;
    const dim3 grid(Blocks(a.outputs, kSubWarps * kOuts));
    if (use_g64) {
      return AffineLaunch<kAffineM1Warps * 32U>(
          AffineBf16OffsetMnBit8StreamKernel<kM, kDynamicM, kGlu, false, kOuts, kLanes>, grid, 0U,
          s, 1U, a);
    }
    return AffineLaunch<kAffineM1Warps * 32U>(
        AffineBf16OffsetMnBit8StreamKernel<kM, kDynamicM, kGlu, true, kOuts, kLanes>, grid, 0U, s,
        1U, a);
  };
  if (a.w.k < 512U) {
    constexpr std::uint32_t kSubWarps16 = (kAffineM1Warps * 32U) / 16U;
    if constexpr (!kGlu && !kDynamicM) {
      if (a.outputs >= 2U * sms * kSubWarps16 * 2U) {
        return launch_stream.template operator()<2U, 16U>();
      }
    }
    return launch_stream.template operator()<1U, 16U>();
  }
  const std::uint32_t total_steps = a.w.k >> 9U;
  if (total_steps >= 8U && a.outputs <= 16U) {
    const dim3 grid(a.outputs);
    if (use_g64) {
      return AffineLaunch<8U * 32U>(
          AffineBf16OffsetMnBit8WarpKReduceKernel<kM, kDynamicM, kGlu, false, 8U>, grid, 0U, s, 1U,
          a);
    }
    return AffineLaunch<8U * 32U>(
        AffineBf16OffsetMnBit8WarpKReduceKernel<kM, kDynamicM, kGlu, true, 8U>, grid, 0U, s, 1U, a);
  }
  if ((total_steps >= 2U && a.outputs <= 2U * sms) ||
      (total_steps >= 4U && a.outputs <= 4U * sms * kAffineM1Warps)) {
    const dim3 grid(a.outputs);
    if (use_g64) {
      return AffineLaunch<4U * 32U>(
          AffineBf16OffsetMnBit8WarpKReduceKernel<kM, kDynamicM, kGlu, false, 4U>, grid, 0U, s, 1U,
          a);
    }
    return AffineLaunch<4U * 32U>(
        AffineBf16OffsetMnBit8WarpKReduceKernel<kM, kDynamicM, kGlu, true, 4U>, grid, 0U, s, 1U, a);
  }
  if constexpr (!kGlu && !kDynamicM) {
    if (a.outputs >= 2U * sms * kAffineM1Warps * 2U) {
      return launch_stream.template operator()<2U, 32U>();
    }
  }
  return launch_stream.template operator()<1U, 32U>();
}

template <bool kGlu>
bool TryLaunchAffineBf16OffsetMn(const Args& a, Stream stream) {
  if (a.rows < 2U || a.rows > 8U || a.outputs == 0U || a.vector_path != VectorPath::kAutoRows ||
      a.vector_split != 0U || a.vector_cluster != 0U || a.vector_input != 0U ||
      a.vector_mtile != 0U || a.order != nullptr || a.x == nullptr ||
      (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U) {
    return false;
  }
  if (a.w.bits == 8U) {
    if (!AffineBf16OffsetM1WeightFits(a.w)) return false;
    if constexpr (kGlu) {
      if (!AffineBf16OffsetM1WeightFits(a.w2) || a.w2.bits != 8U || a.w2.k != a.w.k ||
          a.w2.group != a.w.group || a.order2 != nullptr || (a.x2 != nullptr && a.x2 != a.x)) {
        return false;
      }
    }
    const bool use_g64 =
        AffineBf16OffsetM1G64Aligned(a.w) && (!kGlu || AffineBf16OffsetM1G64Aligned(a.w2));
    const bool use_g32 =
        AffineBf16OffsetM1G32Aligned(a.w) && (!kGlu || AffineBf16OffsetM1G32Aligned(a.w2));
    if (!use_g64 && !use_g32) return false;
    const AffineDevice device = AffineDeviceOf();
    const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
    auto* const s = static_cast<cudaStream_t>(stream);
    if (a.rows == 2U) return LaunchAffineBf16OffsetMnBit8<2U, false, kGlu>(a, use_g64, sms, s);
    if (a.rows == 3U) return LaunchAffineBf16OffsetMnBit8<3U, false, kGlu>(a, use_g64, sms, s);
    if (a.rows == 4U) return LaunchAffineBf16OffsetMnBit8<4U, false, kGlu>(a, use_g64, sms, s);
    return LaunchAffineBf16OffsetMnBit8<8U, true, kGlu>(a, use_g64, sms, s);
  }
  if (!a.bf16_input_truncation || !AffineBf16OffsetM1WeightFits4(a.w)) return false;
  if constexpr (kGlu) {
    if (!AffineBf16OffsetM1WeightFits4(a.w2) || a.w2.k != a.w.k || a.w2.group != a.w.group ||
        a.order2 != nullptr || (a.x2 != nullptr && a.x2 != a.x)) {
      return false;
    }
  }
  const AffineDevice device = AffineDeviceOf();
  const bool sm8x = (device.arch >= 80 && device.arch < 90);
  if (sm8x && a.rows >= 3U && TryLaunchAffineBf16OffsetSm86SmallMMma(a, kGlu, stream)) {
    return true;
  }
  if (a.rows > 4U) return false;
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool use_g64 =
      AffineBf16OffsetM1G64Aligned(a.w) && (!kGlu || AffineBf16OffsetM1G64Aligned(a.w2));
  const bool use_g32 =
      AffineBf16OffsetM1G32Aligned(a.w) && (!kGlu || AffineBf16OffsetM1G32Aligned(a.w2));
  if (!use_g64 && !use_g32) return false;
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  const std::uint32_t grid16 = Blocks(a.outputs, 16U);
  const std::uint32_t grid8 = Blocks(a.outputs, 8U);
  // When N is too small to saturate all SMs with 4-warp CTAs and K is long, or for short K
  // (512..1024, e.g. shared_expert_down K=640, N=2560) at M=3..4 where scalar FMA suffers tail
  // lane waste, defer to AffineQmmVec256Kernel (sm_90+) MMA tensor cores.
  if (a.rows >= 3U && device.mma && device.arch >= 90 &&
      ((grid16 < 2U * sms && a.w.k >= 1024U) || (a.w.k >= 512U && a.w.k <= 1024U))) {
    return false;
  }
  const auto launch_w = [&]<std::uint32_t kM, std::uint32_t kWarps>(std::uint32_t gx) -> bool {
    if (use_g64) {
      return AffineLaunch<kWarps * 32U>(AffineBf16OffsetMnVec256Kernel<kM, kGlu, false, kWarps>,
                                        dim3(gx), 0U, s, 1U, a);
    }
    return AffineLaunch<kWarps * 32U>(AffineBf16OffsetMnVec256Kernel<kM, kGlu, true, kWarps>,
                                      dim3(gx), 0U, s, 1U, a);
  };
  const auto run = [&]<std::uint32_t kM>() -> bool {
    if (grid16 >= 6U * sms && a.w.k >= 1024U) return launch_w.template operator()<kM, 4U>(grid16);
    return launch_w.template operator()<kM, 2U>(grid8);
  };
  if (a.rows == 2U) return run.template operator()<2U>();
  if (a.rows == 3U) return run.template operator()<3U>();
  return run.template operator()<4U>();
}

template <std::uint32_t kOuts>
__global__ void __launch_bounds__(kAffineM1Warps * 32U)
    AffineBf16OffsetM1MultiKernel(const MultiArgs a) {
  constexpr std::uint32_t kTileOut = kAffineM1Warps * kOuts;
  __shared__ float4 x_smem[2][32 * 9];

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
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (warp * kOuts);
  const bool active = (n0 < outputs);

  const std::uint8_t* w_ptr[kOuts];
  const std::uint16_t* s_ptr[kOuts];
  const std::uint16_t* b_ptr[kOuts];
  if (active) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t row = first + min(n0 + r, outputs - 1U);
      w_ptr[r] = p.data + (static_cast<std::uint64_t>(row) * p.row_bytes);
      const std::uint64_t soff = static_cast<std::uint64_t>(row) * p.scale_row_bytes;
      s_ptr[r] = reinterpret_cast<const std::uint16_t*>(p.scales + soff);
      b_ptr[r] = reinterpret_cast<const std::uint16_t*>(p.biases + soff);
    }
  }

  const std::uint32_t chunks = p.k >> 5U;
  const std::uint32_t full_iters = chunks >> 5U;
  const bool grp32 = (p.group == 32U);
  const bool sb_al4 = ((p.scale_row_bytes & 3U) == 0U) &&
                      ((reinterpret_cast<std::uintptr_t>(p.scales) & 3U) == 0U) &&
                      ((reinterpret_cast<std::uintptr_t>(p.biases) & 3U) == 0U);

  // Coherent loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK (RE-069).
  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kOuts], float (&sv)[kOuts],
                          float (&bv)[kOuts]) {
    const std::uint32_t grp = grp32 ? c : (c >> 1U);
    const std::uint32_t pair = grp >> 1U;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      wc[r] = *reinterpret_cast<const uint4*>(w_ptr[r] + (static_cast<std::uint64_t>(c) << 4U));
      if (sb_al4) {
        const std::uint32_t sp = reinterpret_cast<const std::uint32_t*>(s_ptr[r])[pair];
        const std::uint32_t bp = reinterpret_cast<const std::uint32_t*>(b_ptr[r])[pair];
        sv[r] = __uint_as_float((grp & 1U) != 0U ? (sp & ~0xFFFFU) : (sp << 16U));
        bv[r] = __uint_as_float((grp & 1U) != 0U ? (bp & ~0xFFFFU) : (bp << 16U));
      } else {
        sv[r] = __uint_as_float(static_cast<std::uint32_t>(s_ptr[r][grp]) << 16U);
        bv[r] = __uint_as_float(static_cast<std::uint32_t>(b_ptr[r][grp]) << 16U);
      }
    }
  };

  if (full_iters > 0U && active && (lane & 7U) == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      asm volatile(
          "prefetch.global.L2 [%0];" ::"l"(w_ptr[r] + (static_cast<std::uint64_t>(lane) << 4U)));
    }
  }
  DecodePdlSync();
  uint4 wc_cur[kOuts];
  float sv_cur[kOuts];
  float bv_cur[kOuts];
  if (full_iters > 0U && active) {
    load_w(lane, wc_cur, sv_cur, bv_cur);
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_chunk, std::uint32_t valid_chunks) {
    const auto* const x_base =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(base_chunk) << 5U));
#pragma unroll
    for (std::uint32_t i = 0U; i < 2U; ++i) {
      const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
      const std::uint32_t ch = idx >> 3U;
      const std::uint32_t vec = idx & 7U;
      if (ch < valid_chunks) {
        x_smem[stage][(ch * 9U) + vec] = x_base[idx];
      }
    }
  };

  const auto compute_chunk = [&](int stage, const uint4(&wc)[kOuts], const float (&sv)[kOuts],
                                 const float (&bv)[kOuts], float (&acc)[kOuts]) {
    const float4* const x4 = &x_smem[stage][lane * 9U];
    float sx = 0.0f;
    float qd[kOuts];
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) qd[r] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 xa = x4[2 * q];
      const float4 xb = x4[(2 * q) + 1];
      sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        qd[r] += AffineM1Dot8(word, xa, xb);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      acc[r] = fmaf(sv[r], qd[r], fmaf(bv[r], sx, acc[r]));
    }
  };

  float acc[kOuts];
#pragma unroll
  for (std::uint32_t r = 0U; r < kOuts; ++r) acc[r] = 0.0f;
  if (full_iters > 0U) {
    load_x_stage(0, 0U, 32U);
    __syncthreads();
  }
  for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
    const int cur_stage = static_cast<int>(iter & 1U);
    const int nxt_stage = cur_stage ^ 1;
    uint4 wc_nxt[kOuts];
    float sv_nxt[kOuts];
    float bv_nxt[kOuts];
    if (iter + 1U < full_iters) {
      if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sv_nxt, bv_nxt);
      load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
    }
    if (active) {
      compute_chunk(cur_stage, wc_cur, sv_cur, bv_cur, acc);
    }
    if (iter + 1U < full_iters) {
      __syncthreads();
      if (active) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          wc_cur[r] = wc_nxt[r];
          sv_cur[r] = sv_nxt[r];
          bv_cur[r] = bv_nxt[r];
        }
      }
    }
  }
  if ((chunks & 31U) != 0U) {
    const int tail_stage = static_cast<int>(full_iters & 1U);
    load_x_stage(tail_stage, full_iters << 5U, chunks & 31U);
    __syncthreads();
    const std::uint32_t c = (full_iters << 5U) + lane;
    if (active && c < chunks) {
      load_w(c, wc_cur, sv_cur, bv_cur);
      compute_chunk(tail_stage, wc_cur, sv_cur, bv_cur, acc);
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset);
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t n = n0 + r;
      if (n < outputs) y_base[n] = acc[r] * RowScale(p, first + n);
    }
  }
}

template <bool kGrp32, std::uint32_t kOuts, int kBits = 4>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, 4)
    AffineBf16OffsetM1Vec256MultiKernel(const MultiArgs a) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  constexpr std::uint32_t kTileOut = kAffineM1Warps * kOuts;
  constexpr std::uint64_t kStepBytes = static_cast<std::uint64_t>(8U * kBits);
  using Codes = AffineCodes64<kBits>;
  using Sb = AffineM1Sb<kGrp32>;
  __shared__ float4 x_smem[2][32][16 + 1];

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
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (warp * kOuts);
  const bool active = (n0 < outputs);
  const std::uint32_t max_o = active ? (outputs - 1U - n0) : 0U;

  const std::uint32_t base_r = active ? (first + n0) : 0U;
  const std::uint8_t* const w_base = p.data + (static_cast<std::uint64_t>(base_r) * p.row_bytes);
  const std::uint8_t* const s_base =
      p.scales + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);
  const std::uint8_t* const b_base =
      p.biases + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);

  const std::uint32_t groups = p.k >> 6U;
  const std::uint32_t full_iters = groups >> 5U;
  const std::uint32_t tail = groups & 31U;

  // Coherent scale/bias loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK
  // (RE-069).
  const auto load_w = [&](std::uint32_t g, Codes(&wc)[kOuts], Sb(&sb)[kOuts]) {
    const std::uint64_t w_goff = static_cast<std::uint64_t>(g) * kStepBytes;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_goff;
      const std::uint64_t soff = static_cast<std::uint64_t>(ro) * p.scale_row_bytes;
      wc[r] = LoadAffineCodes64NoAlloc<kBits>(w_base + woff);
      if constexpr (kGrp32) {
        sb[r].s = reinterpret_cast<const std::uint32_t*>(s_base + soff)[g];
        sb[r].b = reinterpret_cast<const std::uint32_t*>(b_base + soff)[g];
      } else {
        const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s_base + soff)[g];
        const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b_base + soff)[g];
        sb[r].sb = sv | (bv << 16U);
      }
    }
  };

  if (active && (full_iters > 0U || lane < tail) && (lane & 3U) == 0U) {
    const std::uint64_t w_goff = static_cast<std::uint64_t>(lane) * kStepBytes;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(
          w_base + (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_goff));
    }
  }
  DecodePdlSync();
  Codes wc_cur[kOuts];
  Sb sb_cur[kOuts];
  if (full_iters > 0U) {
    if (active) load_w(lane, wc_cur, sb_cur);
  } else if (active && lane < tail) {
    load_w(lane, wc_cur, sb_cur);
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_grp, std::uint32_t valid_grps) {
    const auto* const x_base =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(base_grp) << 6U));
#pragma unroll
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
      const std::uint32_t grp = idx >> 4U;
      const std::uint32_t vec = idx & 15U;
      if (grp < valid_grps) {
        x_smem[stage][grp][vec] = x_base[idx];
      }
    }
  };

  const auto compute_chunk = [&](int stage, const Codes(&wc)[kOuts], const Sb(&sb)[kOuts],
                                 float (&acc)[kOuts]) {
    const float4* const x4 = x_smem[stage][lane];
    float sx0 = 0.0f;
    float qd0[kOuts];
    if constexpr (kBits == 4) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) qd0[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
        sx0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].v.lo.x
                                     : (q == 1) ? wc[r].v.lo.y
                                     : (q == 2) ? wc[r].v.lo.z
                                                : wc[r].v.lo.w;
          qd0[r] += AffineM1Dot8(word, xa, xb);
        }
      }
    } else {
      sx0 = AffineSum32(x4);
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        qd0[r] = AffineDot32Half<kBits>(wc[r], 0, x4);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      float sv;
      float bv;
      if constexpr (kGrp32) {
        sv = __uint_as_float(sb[r].s << 16U);
        bv = __uint_as_float(sb[r].b << 16U);
      } else {
        sv = __uint_as_float(sb[r].sb << 16U);
        bv = __uint_as_float(sb[r].sb & ~0xFFFFU);
      }
      acc[r] = fmaf(sv, qd0[r], fmaf(bv, sx0, acc[r]));
    }
    float sx1 = 0.0f;
    float qd1[kOuts];
    if constexpr (kBits == 4) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) qd1[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[8 + (2 * q)];
        const float4 xb = x4[8 + (2 * q) + 1];
        sx1 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].v.hi.x
                                     : (q == 1) ? wc[r].v.hi.y
                                     : (q == 2) ? wc[r].v.hi.z
                                                : wc[r].v.hi.w;
          qd1[r] += AffineM1Dot8(word, xa, xb);
        }
      }
    } else {
      sx1 = AffineSum32(x4 + 8);
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        qd1[r] = AffineDot32Half<kBits>(wc[r], 1, x4 + 8);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      float sv;
      float bv;
      if constexpr (kGrp32) {
        sv = __uint_as_float(sb[r].s & ~0xFFFFU);
        bv = __uint_as_float(sb[r].b & ~0xFFFFU);
      } else {
        sv = __uint_as_float(sb[r].sb << 16U);
        bv = __uint_as_float(sb[r].sb & ~0xFFFFU);
      }
      acc[r] = fmaf(sv, qd1[r], fmaf(bv, sx1, acc[r]));
    }
  };

  float acc[kOuts];
#pragma unroll
  for (std::uint32_t r = 0U; r < kOuts; ++r) acc[r] = 0.0f;
  if (full_iters == 0U) {
    load_x_stage(0, 0U, tail);
    __syncthreads();
    if (active && lane < tail) {
      compute_chunk(0, wc_cur, sb_cur, acc);
    }
  } else {
    load_x_stage(0, 0U, 32U);
    __syncthreads();
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      const int cur_stage = static_cast<int>(iter & 1U);
      const int nxt_stage = cur_stage ^ 1;
      Codes wc_nxt[kOuts];
      Sb sb_nxt[kOuts];
      if (iter + 1U < full_iters) {
        if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sb_nxt);
        load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
      } else if (tail != 0U) {
        if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_nxt, sb_nxt);
        load_x_stage(nxt_stage, full_iters << 5U, tail);
      }
      if (active) {
        compute_chunk(cur_stage, wc_cur, sb_cur, acc);
      }
      if (iter + 1U < full_iters) {
        __syncthreads();
        if (active) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kOuts; ++r) {
            wc_cur[r] = wc_nxt[r];
            sb_cur[r] = sb_nxt[r];
          }
        }
      } else if (tail != 0U) {
        __syncthreads();
        if (active && lane < tail) {
          compute_chunk(nxt_stage, wc_nxt, sb_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset);
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t n = n0 + r;
      if (n < outputs) y_base[n] = acc[r] * RowScale(p, first + n);
    }
  }
}

// W11B / W19B: single-launch M=2..4 direct-register multi-projection 4-bit BF16-offset
// affine kernel (single-buffered BF16-rounded x in SMEM, 9/13.5/18 KiB <= 24 KiB for 4 CTAs/SM,
// 1x weight unpack across kM rows, STACK:0).
template <std::uint32_t kM, bool kGrp32, std::uint32_t kWarps>
__global__ void __launch_bounds__(kWarps * 32U, 6)
    AffineBf16OffsetMnVec256MultiKernel(const MultiArgs a) {
  constexpr std::uint32_t kTileOut = kWarps * 4U;
  using Sb = AffineM1Sb<kGrp32>;
  __shared__ uint4 x_smem[2][kM][8][8];
  __shared__ float x_sum_smem[2][kM][16];

  std::uint32_t tile_off[kMaxMultiProjs + 1];
  tile_off[0] = 0U;
#pragma unroll
  for (std::uint32_t i = 0U; i < kMaxMultiProjs; ++i) {
    tile_off[i + 1] =
        tile_off[i] + (i < a.num_projs ? ((a.outputs[i] + kTileOut - 1U) / kTileOut) : 0U);
  }
  const std::uint32_t tile_n = blockIdx.x;
  if (tile_n >= tile_off[a.num_projs]) {
    DecodePdlLc();
    return;
  }
  std::uint32_t proj = 0U;
#pragma unroll
  for (std::uint32_t i = 1U; i < kMaxMultiProjs; ++i) {
    if (i < a.num_projs && tile_n >= tile_off[i]) proj = i;
  }
  const Operand p = a.w[proj];
  const std::uint32_t first = a.first[proj];
  const std::uint32_t outputs = a.outputs[proj];
  float* const y_base = a.y[proj];
  const std::uint64_t y_stride = a.y_stride[proj];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t out = ((tile_n - tile_off[proj]) * kTileOut) + sub_id;
  const bool active = (out < outputs);

  const std::uint32_t base_r = active ? (first + out) : 0U;
  const std::uint8_t* const w_base = p.data + (static_cast<std::uint64_t>(base_r) * p.row_bytes);
  const std::uint8_t* const s_base =
      p.scales + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);
  const std::uint8_t* const b_base =
      p.biases + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);

  const std::uint32_t num_grps = p.k >> 6U;
  const std::uint32_t full_iters = num_grps >> 3U;
  const std::uint32_t tail = num_grps & 7U;

  // Coherent scale/bias loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK
  // (RE-069).
  const auto load_w = [&](std::uint32_t g, AffineVec256& wc, Sb& sb) {
    const std::uint64_t w_goff = static_cast<std::uint64_t>(g) << 5U;
    wc = LoadAffine256NoAlloc(w_base + w_goff);
    if constexpr (kGrp32) {
      sb.s = reinterpret_cast<const std::uint32_t*>(s_base)[g];
      sb.b = reinterpret_cast<const std::uint32_t*>(b_base)[g];
    } else {
      const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s_base)[g];
      const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b_base)[g];
      sb.sb = sv | (bv << 16U);
    }
  };

  if (active && (full_iters != 0U || sub_lane < tail) && (sub_lane & 3U) == 0U) {
    const std::uint64_t w_goff = static_cast<std::uint64_t>(sub_lane) << 5U;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(w_base + w_goff));
    if (sub_lane == 0U) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(s_base));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(b_base));
    }
  }
  DecodePdlSync();
  AffineVec256 wc_cur;
  Sb sb_cur;
  if (active && (full_iters != 0U || sub_lane < tail)) {
    load_w(sub_lane, wc_cur, sb_cur);
  }

  const auto load_x_stage = [&](std::uint32_t buf, std::uint32_t base_grp,
                                std::uint32_t valid_grps) {
    if constexpr (kWarps == 4U) {
      const std::uint32_t m_off = tid >> 6U;
      const std::uint32_t idx = tid & 63U;
      const std::uint32_t grp = idx >> 3U;
      const std::uint32_t vec = idx & 7U;
#pragma unroll
      for (std::uint32_t m0 = 0U; m0 < kM; m0 += 2U) {
        const std::uint32_t m = m0 + m_off;
        float s8 = 0.0f;
        if (m < kM && grp < valid_grps) {
          const auto* const x_base =
              reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                              (static_cast<std::uint64_t>(base_grp) << 6U));
          const float4 va = x_base[2U * idx];
          const float4 vb = x_base[(2U * idx) + 1U];
          const uint4 xv = make_uint4(decode::PackPair<__nv_bfloat16>(va.x, va.y),
                                      decode::PackPair<__nv_bfloat16>(va.z, va.w),
                                      decode::PackPair<__nv_bfloat16>(vb.x, vb.y),
                                      decode::PackPair<__nv_bfloat16>(vb.z, vb.w));
          x_smem[buf][m][grp][vec ^ grp] = xv;
          s8 = AffineSum8Bf16(xv);
        }
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
        if (m < kM && grp < valid_grps && (vec & 3U) == 0U) {
          x_sum_smem[buf][m][(grp << 1U) + (vec >> 2U)] = s8;
        }
      }
    } else {
      const std::uint32_t idx = tid;
      const std::uint32_t grp = idx >> 3U;
      const std::uint32_t vec = idx & 7U;
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        float s8 = 0.0f;
        if (grp < valid_grps) {
          const auto* const x_base =
              reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                              (static_cast<std::uint64_t>(base_grp) << 6U));
          const float4 va = x_base[2U * idx];
          const float4 vb = x_base[(2U * idx) + 1U];
          const uint4 xv = make_uint4(decode::PackPair<__nv_bfloat16>(va.x, va.y),
                                      decode::PackPair<__nv_bfloat16>(va.z, va.w),
                                      decode::PackPair<__nv_bfloat16>(vb.x, vb.y),
                                      decode::PackPair<__nv_bfloat16>(vb.z, vb.w));
          x_smem[buf][m][grp][vec ^ grp] = xv;
          s8 = AffineSum8Bf16(xv);
        }
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
        if (grp < valid_grps && (vec & 3U) == 0U) {
          x_sum_smem[buf][m][(grp << 1U) + (vec >> 2U)] = s8;
        }
      }
    }
  };

  const auto compute_half = [&](std::uint32_t buf, int q_base, bool hi, const AffineVec256& wc,
                                const Sb& sb, float (&acc)[kM]) {
    float qd[kM];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) qd[m] = 0.0f;
    const uint4 wv = hi ? wc.hi : wc.lo;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const std::uint32_t word = (q == 0) ? wv.x : (q == 1) ? wv.y : (q == 2) ? wv.z : wv.w;
      const float2 p0 = AffineUnpack2F16(word);
      const float2 p1 = AffineUnpack2F16(word >> 4U);
      const float2 p2 = AffineUnpack2F16(word >> 8U);
      const float2 p3 = AffineUnpack2F16(word >> 12U);
      const std::uint32_t swz = (static_cast<std::uint32_t>(q_base + q)) ^ sub_lane;
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        const uint4 xv = x_smem[buf][m][sub_lane][swz];
        const float4 xa =
            make_float4(__uint_as_float(xv.x << 16U), __uint_as_float(xv.x & ~0xFFFFU),
                        __uint_as_float(xv.y << 16U), __uint_as_float(xv.y & ~0xFFFFU));
        const float4 xb =
            make_float4(__uint_as_float(xv.z << 16U), __uint_as_float(xv.z & ~0xFFFFU),
                        __uint_as_float(xv.w << 16U), __uint_as_float(xv.w & ~0xFFFFU));
        float s0 = fmaf(p0.x, xa.x, 0.0f);
        float s1 = fmaf(p0.y, xb.x, 0.0f);
        s0 = fmaf(p1.x, xa.y, s0);
        s1 = fmaf(p1.y, xb.y, s1);
        s0 = fmaf(p2.x, xa.z, s0);
        s1 = fmaf(p2.y, xb.z, s1);
        s0 = fmaf(p3.x, xa.w, s0);
        s1 = fmaf(p3.y, xb.w, s1);
        qd[m] += s0 + s1;
      }
    }
    const std::uint32_t sum_idx = (sub_lane << 1U) + (hi ? 1U : 0U);
    float sv;
    float bv;
    if constexpr (kGrp32) {
      sv = hi ? __uint_as_float(sb.s & ~0xFFFFU) : __uint_as_float(sb.s << 16U);
      bv = hi ? __uint_as_float(sb.b & ~0xFFFFU) : __uint_as_float(sb.b << 16U);
    } else {
      sv = __uint_as_float(sb.sb << 16U);
      bv = __uint_as_float(sb.sb & ~0xFFFFU);
    }
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      acc[m] = fmaf(sv, qd[m], fmaf(bv, x_sum_smem[buf][m][sum_idx], acc[m]));
    }
  };

  float acc[kM];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) acc[m] = 0.0f;

  load_x_stage(0U, 0U, (full_iters != 0U) ? 8U : tail);
  __syncthreads();
  if (full_iters == 0U) {
    if (active && sub_lane < tail) {
      compute_half(0U, 0, false, wc_cur, sb_cur, acc);
      compute_half(0U, 4, true, wc_cur, sb_cur, acc);
    }
  } else {
    std::uint32_t buf = 0U;
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      const std::uint32_t nxt_buf = buf ^ 1U;
      const bool has_nxt = (iter + 1U < full_iters) || (tail != 0U);
      AffineVec256 wc_nxt;
      Sb sb_nxt;
      if (iter + 1U < full_iters) {
        if (active) load_w(((iter + 1U) << 3U) + sub_lane, wc_nxt, sb_nxt);
      } else if (tail != 0U) {
        if (active && sub_lane < tail) load_w((full_iters << 3U) + sub_lane, wc_nxt, sb_nxt);
      }
      if (has_nxt) {
        load_x_stage(nxt_buf, (iter + 1U) << 3U, (iter + 1U < full_iters) ? 8U : tail);
      }
      if (active) {
        compute_half(buf, 0, false, wc_cur, sb_cur, acc);
        compute_half(buf, 4, true, wc_cur, sb_cur, acc);
      }
      if (has_nxt) {
        __syncthreads();
        buf = nxt_buf;
        wc_cur = wc_nxt;
        sb_cur = sb_nxt;
      }
    }
    if (tail != 0U && active && sub_lane < tail) {
      compute_half(buf, 0, false, wc_cur, sb_cur, acc);
      compute_half(buf, 4, true, wc_cur, sb_cur, acc);
    }
  }
  DecodePdlLc();

#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
    acc[m] += __shfl_down_sync(0xFFFFFFFFU, acc[m], 4, 8);
    acc[m] += __shfl_down_sync(0xFFFFFFFFU, acc[m], 2, 8);
    acc[m] += __shfl_down_sync(0xFFFFFFFFU, acc[m], 1, 8);
    if (active && sub_lane == 0U) {
      const std::uint64_t y_row = static_cast<std::uint64_t>(m) * y_stride;
      y_base[y_row + out] = acc[m] * RowScale(p, first + out);
    }
  }
}

// Zero-SMEM, zero-__syncthreads() streaming warp multi-projection GEMM for
// 8-bit MLX BF16-offset affine weights (M=2..8).
template <std::uint32_t kM, bool kDynamicM, bool kGrp32, std::uint32_t kOuts,
          std::uint32_t kLanesPerRow>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, 4)
    AffineBf16OffsetMnBit8StreamMultiKernel(const MultiArgs a) {
  static_assert(kLanesPerRow == 16U || kLanesPerRow == 32U);
  static_assert(kM >= 2U && kM <= 8U);
  constexpr std::uint32_t kSubWarpsPerCta = (kAffineM1Warps * 32U) / kLanesPerRow;
  constexpr std::uint32_t kTileOut = kSubWarpsPerCta * kOuts;
  constexpr std::uint32_t kGrpChunkShift = kGrp32 ? 1U : 2U;
  const std::uint32_t active_m = kDynamicM ? a.rows : kM;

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
  const std::uint64_t y_stride = a.y_stride[proj];
  const std::uint32_t sub_warp = threadIdx.x / kLanesPerRow;
  const std::uint32_t sub_lane = threadIdx.x & (kLanesPerRow - 1U);
  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (sub_warp * kOuts);
  const bool active = (n0 < outputs);
  const std::uint32_t max_o = active ? (outputs - 1U - n0) : 0U;

  const std::uint32_t base_r = active ? (first + n0) : 0U;
  const std::uint8_t* const w_base = p.data + (static_cast<std::uint64_t>(base_r) * p.row_bytes);
  const std::uint8_t* const s_base =
      p.scales + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);
  const std::uint8_t* const b_base =
      p.biases + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);

  const std::uint32_t chunks = p.k >> 4U;
  const std::uint32_t full_iters = chunks / kLanesPerRow;
  const std::uint32_t tail = chunks & (kLanesPerRow - 1U);

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kOuts], std::uint32_t (&sb)[kOuts]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t g = c >> kGrpChunkShift;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_coff;
      const std::uint64_t soff = static_cast<std::uint64_t>(ro) * p.scale_row_bytes;
      wc[r] = LoadAffine128NoAlloc(w_base + woff);
      const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s_base + soff)[g];
      const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b_base + soff)[g];
      sb[r] = sv | (bv << 16U);
    }
  };

  const auto compute_step = [&](std::uint32_t c, const uint4(&wc)[kOuts],
                                const std::uint32_t (&sb)[kOuts], float (&acc)[kM][kOuts]) {
    const std::uint64_t x_coff = static_cast<std::uint64_t>(c) << 4U;
    float sx[kM];
    float qd[kM][kOuts];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      sx[m] = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) qd[m][r] = 0.0f;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 p02[kOuts];
      float2 p13[kOuts];
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        p02[r] = AffineUnpack2F16U8(word);
        p13[r] = AffineUnpack2F16U8(word >> 8U);
      }
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        if (!kDynamicM || m < active_m) {
          const float4 xv = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(m) * a.x_stride) + x_coff)[q];
          sx[m] += (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
          for (std::uint32_t r = 0U; r < kOuts; ++r) {
            float s0 = fmaf(p02[r].x, xv.x, 0.0f);
            float s1 = fmaf(p13[r].x, xv.y, 0.0f);
            s0 = fmaf(p02[r].y, xv.z, s0);
            s1 = fmaf(p13[r].y, xv.w, s1);
            qd[m][r] += s0 + s1;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        if (!kDynamicM || m < active_m) {
          acc[m][r] = fmaf(sv, qd[m][r], fmaf(bv, sx[m], acc[m][r]));
        }
      }
    }
  };

  if (active && (full_iters > 0U || sub_lane < tail) && (sub_lane & 7U) == 0U) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(sub_lane) << 4U;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(
          w_base + (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_coff));
    }
  }
  DecodePdlSync();

  float acc[kM][kOuts];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) acc[m][r] = 0.0f;
  }

  if (active) {
    if constexpr (kM * kOuts >= 8U) {
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc[kOuts];
        std::uint32_t sb[kOuts];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
      if (tail != 0U && sub_lane < tail) {
        const std::uint32_t cur_c = (full_iters * kLanesPerRow) + sub_lane;
        uint4 wc[kOuts];
        std::uint32_t sb[kOuts];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
    } else if (full_iters == 0U) {
      if (sub_lane < tail) {
        uint4 wc[kOuts];
        std::uint32_t sb[kOuts];
        load_w(sub_lane, wc, sb);
        compute_step(sub_lane, wc, sb, acc);
      }
    } else {
      uint4 wc_cur[kOuts];
      std::uint32_t sb_cur[kOuts];
      load_w(sub_lane, wc_cur, sb_cur);
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc_nxt[kOuts];
        std::uint32_t sb_nxt[kOuts];
        if (iter + 1U < full_iters) {
          load_w(((iter + 1U) * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        } else if (tail != 0U && sub_lane < tail) {
          load_w((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        }
        compute_step(cur_c, wc_cur, sb_cur, acc);
        if (iter + 1U < full_iters) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kOuts; ++r) {
            wc_cur[r] = wc_nxt[r];
            sb_cur[r] = sb_nxt[r];
          }
        } else if (tail != 0U && sub_lane < tail) {
          compute_step((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

#pragma unroll
  for (int offset = static_cast<int>(kLanesPerRow / 2U); offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      if (!kDynamicM || m < active_m) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          acc[m][r] +=
              __shfl_down_sync(0xFFFFFFFFU, acc[m][r], offset, static_cast<int>(kLanesPerRow));
        }
      }
    }
  }
  if (active && sub_lane == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t n = n0 + r;
      if (n < outputs) {
        const float rs = RowScale(p, first + n);
#pragma unroll
        for (std::uint32_t m = 0U; m < kM; ++m) {
          if (!kDynamicM || m < active_m) {
            const std::uint64_t y_row = static_cast<std::uint64_t>(m) * y_stride;
            y_base[y_row + n] = acc[m][r] * rs;
          }
        }
      }
    }
  }
}

template <std::uint32_t kM, bool kDynamicM>
bool LaunchAffineBf16OffsetMnBit8Multi(const MultiArgs& a, bool all_g64,
                                       std::uint32_t total_outputs, std::uint32_t sms,
                                       cudaStream_t s) {
  const auto launch_stream_multi = [&]<std::uint32_t kOuts, std::uint32_t kLanes>() -> bool {
    constexpr std::uint32_t kSubWarps = (kAffineM1Warps * 32U) / kLanes;
    constexpr std::uint32_t kTileOut = kSubWarps * kOuts;
    std::uint32_t total_tiles = 0U;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
    }
    if (all_g64) {
      return AffineLaunch<kAffineM1Warps * 32U>(
          AffineBf16OffsetMnBit8StreamMultiKernel<kM, kDynamicM, false, kOuts, kLanes>,
          dim3(total_tiles), 0U, s, 1U, a);
    }
    return AffineLaunch<kAffineM1Warps * 32U>(
        AffineBf16OffsetMnBit8StreamMultiKernel<kM, kDynamicM, true, kOuts, kLanes>,
        dim3(total_tiles), 0U, s, 1U, a);
  };
  if (a.w[0].k < 512U) {
    constexpr std::uint32_t kSubWarps16 = (kAffineM1Warps * 32U) / 16U;
    if constexpr (!kDynamicM) {
      if (total_outputs >= 2U * sms * kSubWarps16 * 2U) {
        return launch_stream_multi.template operator()<2U, 16U>();
      }
    }
    return launch_stream_multi.template operator()<1U, 16U>();
  }
  if constexpr (!kDynamicM) {
    if (total_outputs >= 2U * sms * kAffineM1Warps * 2U) {
      return launch_stream_multi.template operator()<2U, 32U>();
    }
  }
  return launch_stream_multi.template operator()<1U, 32U>();
}

bool TryLaunchAffineBf16OffsetMnMulti(const MultiArgs& a, cudaStream_t s) {
  if (a.rows < 2U || a.rows > 8U || a.permuted || a.x == nullptr ||
      (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U) {
    return false;
  }
  if (a.num_projs > 0U && a.w[0].bits == 8U) {
    std::uint32_t total_outputs = 0U;
    bool all_g64 = true;
    bool all_g32 = true;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      if (!AffineBf16OffsetM1WeightFits(a.w[i]) || a.w[i].bits != 8U || a.w[i].k != a.w[0].k ||
          a.outputs[i] == 0U) {
        return false;
      }
      if (!AffineBf16OffsetM1G64Aligned(a.w[i])) all_g64 = false;
      if (!AffineBf16OffsetM1G32Aligned(a.w[i])) all_g32 = false;
      total_outputs += a.outputs[i];
    }
    if (total_outputs == 0U || (!all_g64 && !all_g32)) return false;
    const AffineDevice device = AffineDeviceOf();
    const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
    if (a.rows == 2U) {
      return LaunchAffineBf16OffsetMnBit8Multi<2U, false>(a, all_g64, total_outputs, sms, s);
    }
    if (a.rows == 3U) {
      return LaunchAffineBf16OffsetMnBit8Multi<3U, false>(a, all_g64, total_outputs, sms, s);
    }
    if (a.rows == 4U) {
      return LaunchAffineBf16OffsetMnBit8Multi<4U, false>(a, all_g64, total_outputs, sms, s);
    }
    return LaunchAffineBf16OffsetMnBit8Multi<8U, true>(a, all_g64, total_outputs, sms, s);
  }
  if (!a.bf16_input_truncation) return false;
  std::uint32_t total_outputs = 0U;
  bool all_g64 = true;
  bool all_g32 = true;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!AffineBf16OffsetM1WeightFits4(a.w[i]) || a.w[i].k != a.w[0].k || a.outputs[i] == 0U) {
      return false;
    }
    if (!AffineBf16OffsetM1G64Aligned(a.w[i])) all_g64 = false;
    if (!AffineBf16OffsetM1G32Aligned(a.w[i])) all_g32 = false;
    total_outputs += a.outputs[i];
  }
  if (total_outputs == 0U) return false;
  const AffineDevice device = AffineDeviceOf();
  const bool sm8x = (device.arch >= 80 && device.arch < 90);
  if (sm8x && a.rows >= 3U && TryLaunchAffineBf16OffsetSm86SmallMMmaMulti(a, s)) {
    return true;
  }
  if (a.rows > 4U || (!all_g64 && !all_g32)) {
    return false;
  }
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  std::uint32_t total_tiles16 = 0U;
  std::uint32_t total_tiles8 = 0U;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    total_tiles16 += (a.outputs[i] + 15U) / 16U;
    total_tiles8 += (a.outputs[i] + 7U) / 8U;
  }
  const bool use_w4 = (total_tiles16 >= 6U * sms);
  const auto run = [&]<std::uint32_t kM>() -> bool {
    if (use_w4) {
      if (all_g64) {
        return AffineLaunch<128U>(AffineBf16OffsetMnVec256MultiKernel<kM, false, 4U>,
                                  dim3(total_tiles16), 0U, s, 1U, a);
      }
      return AffineLaunch<128U>(AffineBf16OffsetMnVec256MultiKernel<kM, true, 4U>,
                                dim3(total_tiles16), 0U, s, 1U, a);
    }
    if (all_g64) {
      return AffineLaunch<64U>(AffineBf16OffsetMnVec256MultiKernel<kM, false, 2U>,
                               dim3(total_tiles8), 0U, s, 1U, a);
    }
    return AffineLaunch<64U>(AffineBf16OffsetMnVec256MultiKernel<kM, true, 2U>, dim3(total_tiles8),
                             0U, s, 1U, a);
  };
  if (a.rows == 2U) return run.template operator()<2U>();
  if (a.rows == 3U) return run.template operator()<3U>();
  return run.template operator()<4U>();
}

// Zero-SMEM, zero-__syncthreads() streaming warp multi-projection GEMV for
// 8-bit MLX BF16-offset affine weights (M=1).
template <bool kGrp32, std::uint32_t kOuts, std::uint32_t kLanesPerRow>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, 4)
    AffineBf16OffsetM1Bit8StreamMultiKernel(const MultiArgs a) {
  static_assert(kLanesPerRow == 16U || kLanesPerRow == 32U);
  constexpr std::uint32_t kSubWarpsPerCta = (kAffineM1Warps * 32U) / kLanesPerRow;
  constexpr std::uint32_t kTileOut = kSubWarpsPerCta * kOuts;
  constexpr std::uint32_t kGrpChunkShift = kGrp32 ? 1U : 2U;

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
  const std::uint32_t sub_warp = threadIdx.x / kLanesPerRow;
  const std::uint32_t sub_lane = threadIdx.x & (kLanesPerRow - 1U);
  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (sub_warp * kOuts);
  const bool active = (n0 < outputs);
  const std::uint32_t max_o = active ? (outputs - 1U - n0) : 0U;

  const std::uint32_t base_r = active ? (first + n0) : 0U;
  const std::uint8_t* const w_base = p.data + (static_cast<std::uint64_t>(base_r) * p.row_bytes);
  const std::uint8_t* const s_base =
      p.scales + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);
  const std::uint8_t* const b_base =
      p.biases + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);

  const std::uint32_t chunks = p.k >> 4U;
  const std::uint32_t full_iters = chunks / kLanesPerRow;
  const std::uint32_t tail = chunks & (kLanesPerRow - 1U);

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kOuts], std::uint32_t (&sb)[kOuts]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t g = c >> kGrpChunkShift;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_coff;
      const std::uint64_t soff = static_cast<std::uint64_t>(ro) * p.scale_row_bytes;
      wc[r] = LoadAffine128NoAlloc(w_base + woff);
      const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s_base + soff)[g];
      const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b_base + soff)[g];
      sb[r] = sv | (bv << 16U);
    }
  };

  const auto compute_step = [&](std::uint32_t c, const uint4(&wc)[kOuts],
                                const std::uint32_t (&sb)[kOuts], float (&acc)[kOuts]) {
    const auto* const x4 =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(c) << 4U));
    float sx = 0.0f;
    float qd[kOuts];
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) qd[r] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 xv = x4[q];
      sx += (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        qd[r] += AffineM1Dot4U8(word, xv);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
      acc[r] = fmaf(sv, qd[r], fmaf(bv, sx, acc[r]));
    }
  };

  if (active && (full_iters > 0U || sub_lane < tail) && (sub_lane & 7U) == 0U) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(sub_lane) << 4U;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(
          w_base + (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_coff));
    }
  }
  DecodePdlSync();

  float acc[kOuts];
#pragma unroll
  for (std::uint32_t r = 0U; r < kOuts; ++r) acc[r] = 0.0f;

  if (active) {
    if constexpr (kOuts >= 4U) {
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc[kOuts];
        std::uint32_t sb[kOuts];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
      if (tail != 0U && sub_lane < tail) {
        const std::uint32_t cur_c = (full_iters * kLanesPerRow) + sub_lane;
        uint4 wc[kOuts];
        std::uint32_t sb[kOuts];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
    } else if (full_iters == 0U) {
      if (sub_lane < tail) {
        uint4 wc[kOuts];
        std::uint32_t sb[kOuts];
        load_w(sub_lane, wc, sb);
        compute_step(sub_lane, wc, sb, acc);
      }
    } else {
      uint4 wc_cur[kOuts];
      std::uint32_t sb_cur[kOuts];
      load_w(sub_lane, wc_cur, sb_cur);
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc_nxt[kOuts];
        std::uint32_t sb_nxt[kOuts];
        if (iter + 1U < full_iters) {
          load_w(((iter + 1U) * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        } else if (tail != 0U && sub_lane < tail) {
          load_w((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        }
        compute_step(cur_c, wc_cur, sb_cur, acc);
        if (iter + 1U < full_iters) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kOuts; ++r) {
            wc_cur[r] = wc_nxt[r];
            sb_cur[r] = sb_nxt[r];
          }
        } else if (tail != 0U && sub_lane < tail) {
          compute_step((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

#pragma unroll
  for (int offset = static_cast<int>(kLanesPerRow / 2U); offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset, static_cast<int>(kLanesPerRow));
    }
  }
  if (active && sub_lane == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t n = n0 + r;
      if (n < outputs) {
        y_base[n] = acc[r] * RowScale(p, first + n);
      }
    }
  }
}

bool TryLaunchAffineBf16OffsetM1Multi(const MultiArgs& a, cudaStream_t s) {
  if (a.rows != 1U || a.permuted || a.x == nullptr ||
      (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U) {
    return false;
  }
  std::uint32_t total_outputs = 0U;
  bool all_g64 = true;
  bool all_g32 = true;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!AffineBf16OffsetM1WeightFits(a.w[i]) || a.w[i].bits != a.w[0].bits ||
        a.w[i].k != a.w[0].k || a.outputs[i] == 0U) {
      return false;
    }
    if (!AffineBf16OffsetM1G64Aligned(a.w[i])) all_g64 = false;
    if (!AffineBf16OffsetM1G32Aligned(a.w[i])) all_g32 = false;
    total_outputs += a.outputs[i];
  }
  if (total_outputs == 0U) return false;
  if (a.w[0].bits == 8U) {
    if (!all_g64 && !all_g32) return false;
    const AffineDevice device = AffineDeviceOf();
    const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
    const auto launch_stream_multi = [&]<std::uint32_t kOuts, std::uint32_t kLanes>() -> bool {
      constexpr std::uint32_t kSubWarps = (kAffineM1Warps * 32U) / kLanes;
      constexpr std::uint32_t kTileOut = kSubWarps * kOuts;
      std::uint32_t total_tiles = 0U;
      for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
        total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
      }
      if (all_g64) {
        return AffineLaunch<kAffineM1Warps * 32U>(
            AffineBf16OffsetM1Bit8StreamMultiKernel<false, kOuts, kLanes>, dim3(total_tiles), 0U, s,
            1U, a);
      }
      return AffineLaunch<kAffineM1Warps * 32U>(
          AffineBf16OffsetM1Bit8StreamMultiKernel<true, kOuts, kLanes>, dim3(total_tiles), 0U, s,
          1U, a);
    };
    if (a.w[0].k < 512U) {
      constexpr std::uint32_t kSubWarps16 = (kAffineM1Warps * 32U) / 16U;
      if (total_outputs >= 4U * sms * kSubWarps16 * 4U) {
        return launch_stream_multi.template operator()<4U, 16U>();
      }
      if (total_outputs >= 2U * sms * kSubWarps16 * 2U) {
        return launch_stream_multi.template operator()<2U, 16U>();
      }
      return launch_stream_multi.template operator()<1U, 16U>();
    }
    if (total_outputs >= 4U * sms * kAffineM1Warps * 4U) {
      return launch_stream_multi.template operator()<4U, 32U>();
    }
    if (total_outputs >= 2U * sms * kAffineM1Warps * 2U) {
      return launch_stream_multi.template operator()<2U, 32U>();
    }
    return launch_stream_multi.template operator()<1U, 32U>();
  }
  if (a.w[0].bits != 4U) {
    if (!all_g64 && !all_g32) return false;
    constexpr std::uint32_t kTileOut = kAffineM1Warps * 2U;
    std::uint32_t total_tiles = 0U;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
    }
    const auto launch_hi = [&]<int kBits>() -> bool {
      if (all_g64) {
        return AffineLaunch<kAffineM1Warps * 32U>(
            AffineBf16OffsetM1Vec256MultiKernel<false, 2U, kBits>, dim3(total_tiles), 0U, s, 1U, a);
      }
      return AffineLaunch<kAffineM1Warps * 32U>(
          AffineBf16OffsetM1Vec256MultiKernel<true, 2U, kBits>, dim3(total_tiles), 0U, s, 1U, a);
    };
    if (a.w[0].bits == 5U) return launch_hi.template operator()<5>();
    if (a.w[0].bits == 6U) return launch_hi.template operator()<6>();
    return false;
  }
  const AffineDevice device = AffineDeviceOf();
  const bool sm8x = (device.arch >= 80 && device.arch < 90);
  if (sm8x) {
    const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
    const auto launch_sm86 = [&]<std::uint32_t kOuts>() -> bool {
      constexpr std::uint32_t kTileOut = kAffineM1Warps * kOuts;
      std::uint32_t total_tiles = 0U;
      for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
        total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
      }
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetSm86Vec128MultiKernel<1U, kOuts>,
                                                dim3(total_tiles), 0U, s, 1U, a);
    };
    if (total_outputs >= 4U * sms * kAffineM1Warps * 2U) {
      return launch_sm86.template operator()<2U>();
    }
    return launch_sm86.template operator()<1U>();
  }
  if (all_g64 || all_g32) {
    constexpr std::uint32_t kTileOut = kAffineM1Warps * 4U;
    std::uint32_t total_tiles = 0U;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
    }
    if (all_g64) {
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Vec256MultiKernel<false, 4U>,
                                                dim3(total_tiles), 0U, s, 1U, a);
    }
    return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Vec256MultiKernel<true, 4U>,
                                              dim3(total_tiles), 0U, s, 1U, a);
  }
  const auto launch = [&]<std::uint32_t kOuts>() -> bool {
    constexpr std::uint32_t kTileOut = kAffineM1Warps * kOuts;
    std::uint32_t total_tiles = 0U;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
    }
    return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1MultiKernel<kOuts>,
                                              dim3(total_tiles), 0U, s, 1U, a);
  };
  if (total_outputs >= 4096U) return launch.template operator()<8U>();
  return launch.template operator()<4U>();
}

// Direct-register BF16-input 4-bit bias-mode BF16 affine vector kernel for
// decode rows (1..4) with optional BF16 output (used by HcPrepMatch's hc_down
// and hc_up projections on MLX decode). Each lane processes 32 weights (16B
// uint4 codes = 1 group=32 or 1/2 group=64 block) per K-step; kSub16 uses
// 16-lane half-warps (16 rows/CTA) for short K <= 512 (e.g. hc_up K=320 in
// 1 pass), and 32-lane warps (4 warps/CTA = 128 threads) for long K so small-N
// projections (e.g. hc_down N=320 -> 80 CTAs) saturate all 48 SMs.
// Bit-exact row-invariant across kMaxRows; zero SMEM, zero cluster barriers.
template <bool kGrp32, bool kBf16Out, bool kSub16, int kMaxRows>
__global__ void __launch_bounds__(kSub16 ? 256 : 128, 2) AffineBf16IoVecKernel(const Args a) {
  DecodePdlSync();
  constexpr std::uint32_t kLanes = kSub16 ? 16U : 32U;
  constexpr std::uint32_t kRowsPerCta = kSub16 ? 16U : 4U;
  constexpr std::uint32_t kStep = kLanes * 32U;  // 512 (kSub16) or 1024
  const std::uint32_t group_id = threadIdx.x / kLanes;
  const std::uint32_t lane = threadIdx.x & (kLanes - 1U);
  const std::uint32_t out = (blockIdx.x * kRowsPerCta) + group_id;
  if (out >= a.outputs) {
    DecodePdlLc();
    return;
  }

  const std::uint32_t row = a.first + out;
  const std::uint8_t* const w_row = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  const std::uint8_t* const s_row =
      a.w.scales + (static_cast<std::uint64_t>(row) * a.w.scale_row_bytes);
  const std::uint8_t* const b_row =
      a.w.biases != nullptr ? a.w.biases + (static_cast<std::uint64_t>(row) * a.w.scale_row_bytes)
                            : nullptr;
  const auto* const x_base = static_cast<const __nv_bfloat16*>(a.x_bf16);

  float acc[kMaxRows];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;

  auto unpack8 = [](std::uint32_t packed, float sc, float bi, float (&w)[8]) {
    w[0] = fmaf(sc, static_cast<float>(packed & 15U), bi);
    w[1] = fmaf(sc, static_cast<float>((packed >> 4U) & 15U), bi);
    w[2] = fmaf(sc, static_cast<float>((packed >> 8U) & 15U), bi);
    w[3] = fmaf(sc, static_cast<float>((packed >> 12U) & 15U), bi);
    w[4] = fmaf(sc, static_cast<float>((packed >> 16U) & 15U), bi);
    w[5] = fmaf(sc, static_cast<float>((packed >> 20U) & 15U), bi);
    w[6] = fmaf(sc, static_cast<float>((packed >> 24U) & 15U), bi);
    w[7] = fmaf(sc, static_cast<float>((packed >> 28U) & 15U), bi);
  };
  auto dot8_w = [](const float (&w)[8], uint4 xv, float sum) -> float {
    return fmaf(
        __uint_as_float(xv.x << 16U), w[0],
        fmaf(__uint_as_float(xv.x & ~0xFFFFU), w[1],
             fmaf(__uint_as_float(xv.y << 16U), w[2],
                  fmaf(__uint_as_float(xv.y & ~0xFFFFU), w[3],
                       fmaf(__uint_as_float(xv.z << 16U), w[4],
                            fmaf(__uint_as_float(xv.z & ~0xFFFFU), w[5],
                                 fmaf(__uint_as_float(xv.w << 16U), w[6],
                                      fmaf(__uint_as_float(xv.w & ~0xFFFFU), w[7], sum))))))));
  };

  for (std::uint32_t k0 = 0U; k0 < a.w.k; k0 += kStep) {
    const std::uint32_t k = k0 + (lane * 32U);
    if (k < a.w.k) {
      const std::uint32_t g = k >> (kGrp32 ? 5U : 6U);
      const float sc = __uint_as_float(
          static_cast<std::uint32_t>(__ldg(reinterpret_cast<const std::uint16_t*>(s_row) + g))
          << 16U);
      const float bi = a.w.biases != nullptr
                           ? __uint_as_float(static_cast<std::uint32_t>(__ldg(
                                                 reinterpret_cast<const std::uint16_t*>(b_row) + g))
                                             << 16U)
                           : 0.0f;
      const uint4 codes = __ldg(reinterpret_cast<const uint4*>(w_row + (k >> 1U)));
      const std::uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float w[8];
        unpack8(words[q], sc, bi, w);
#pragma unroll
        for (int r = 0; r < kMaxRows; ++r) {
          if (static_cast<std::uint32_t>(r) < a.rows) {
            const auto* const xr =
                x_base + (static_cast<std::uint64_t>(r) * a.x_stride) + k + (q * 8U);
            const uint4 xv = *reinterpret_cast<const uint4*>(xr);
            acc[r] = dot8_w(w, xv, acc[r]);
          }
        }
      }
    }
  }
  DecodePdlLc();

#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) {
    if (static_cast<std::uint32_t>(r) < a.rows) {
      float sum = acc[r];
      const unsigned sync_mask =
          kSub16 ? ((threadIdx.x & 16U) != 0U ? ~0xFFFFU : 0xFFFFU) : 0xFFFFFFFFU;
#pragma unroll
      for (int mask = static_cast<int>(kLanes / 2U); mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(sync_mask, sum, mask);
      }
      if (lane == 0U) {
        if constexpr (kBf16Out) {
          static_cast<__nv_bfloat16*>(
              a.y_bf16)[(static_cast<std::uint64_t>(r) * a.y_stride) + out] = __float2bfloat16(sum);
        } else {
          a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + out] = sum;
        }
      }
    }
  }
}

// W12A / W26A: 32-byte L1::no_allocate.L2::256B split-K BF16-I/O vector kernel for
// long-K small-N projections (e.g. hc_down K=10240, N=320 -> 320 CTAs x 4 warps
// = 26.7 warps/SM, zero wave tail). Uses AffineUnpack2F16 + 1-stage software
// pipelining + coherent scale/bias loads (0 PDL hazards). Bit-exact row-invariant.
template <bool kGrp32, bool kBf16Out, int kMaxRows>
__global__ void __launch_bounds__(128, 4) AffineBf16IoVec256SplitKKernel(const Args a) {
  const std::uint32_t out = blockIdx.x;
  if (out >= a.outputs) {
    DecodePdlLc();
    return;
  }
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t row = a.first + out;
  const std::uint8_t* const w_row = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  const std::uint8_t* const s_row =
      a.w.scales + (static_cast<std::uint64_t>(row) * a.w.scale_row_bytes);
  const std::uint8_t* const b_row =
      a.w.biases != nullptr ? a.w.biases + (static_cast<std::uint64_t>(row) * a.w.scale_row_bytes)
                            : nullptr;
  const auto* const x_base = static_cast<const __nv_bfloat16*>(a.x_bf16);
  const std::uint32_t groups64 = a.w.k >> 6U;

  if (tid < groups64 && (tid & 3U) == 0U) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(w_row + (static_cast<std::uint64_t>(tid) << 5U)));
  }
  if (tid == 0U && groups64 != 0U) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(s_row));
    if (b_row != nullptr) asm volatile("prefetch.global.L2 [%0];" ::"l"(b_row));
  }
  DecodePdlSync();

  auto load_chunk = [&](std::uint32_t g, AffineVec256& wc, std::uint32_t& s_bits,
                        std::uint32_t& b_bits) {
    wc = LoadAffine256NoAlloc(w_row + (static_cast<std::uint64_t>(g) << 5U));
    if constexpr (kGrp32) {
      s_bits = reinterpret_cast<const std::uint32_t*>(s_row)[g];
      b_bits = (b_row != nullptr) ? reinterpret_cast<const std::uint32_t*>(b_row)[g] : 0U;
    } else {
      s_bits = reinterpret_cast<const std::uint16_t*>(s_row)[g];
      b_bits = (b_row != nullptr) ? reinterpret_cast<const std::uint16_t*>(b_row)[g] : 0U;
    }
  };

  auto accum_half = [&](uint4 wv, std::uint32_t k_off, float sc, float bi, float (&acc)[kMaxRows]) {
    float sx[kMaxRows], qd[kMaxRows];
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      sx[r] = 0.0f;
      qd[r] = 0.0f;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const std::uint32_t word = (q == 0) ? wv.x : (q == 1) ? wv.y : (q == 2) ? wv.z : wv.w;
      const float2 p0 = AffineUnpack2F16(word);
      const float2 p1 = AffineUnpack2F16(word >> 4U);
      const float2 p2 = AffineUnpack2F16(word >> 8U);
      const float2 p3 = AffineUnpack2F16(word >> 12U);
#pragma unroll
      for (int r = 0; r < kMaxRows; ++r) {
        if (static_cast<std::uint32_t>(r) < a.rows) {
          const uint4 xv = *reinterpret_cast<const uint4*>(
              x_base + (static_cast<std::uint64_t>(r) * a.x_stride) + k_off + (q * 8U));
          const float4 xa =
              make_float4(__uint_as_float(xv.x << 16U), __uint_as_float(xv.x & ~0xFFFFU),
                          __uint_as_float(xv.y << 16U), __uint_as_float(xv.y & ~0xFFFFU));
          const float4 xb =
              make_float4(__uint_as_float(xv.z << 16U), __uint_as_float(xv.z & ~0xFFFFU),
                          __uint_as_float(xv.w << 16U), __uint_as_float(xv.w & ~0xFFFFU));
          sx[r] += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
          float s0 = fmaf(p0.x, xa.x, 0.0f);
          float s1 = fmaf(p0.y, xb.x, 0.0f);
          s0 = fmaf(p1.x, xa.y, s0);
          s1 = fmaf(p1.y, xb.y, s1);
          s0 = fmaf(p2.x, xa.z, s0);
          s1 = fmaf(p2.y, xb.z, s1);
          s0 = fmaf(p3.x, xa.w, s0);
          s1 = fmaf(p3.y, xb.w, s1);
          qd[r] += s0 + s1;
        }
      }
    }
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      if (static_cast<std::uint32_t>(r) < a.rows) {
        acc[r] = fmaf(sc, qd[r], fmaf(bi, sx[r], acc[r]));
      }
    }
  };

  float acc[kMaxRows];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;

  AffineVec256 wc_cur;
  std::uint32_t s_cur = 0U, b_cur = 0U;
  if (tid < groups64) load_chunk(tid, wc_cur, s_cur, b_cur);

  for (std::uint32_t g = tid; g < groups64; g += 128U) {
    AffineVec256 wc_nxt;
    std::uint32_t s_nxt = 0U, b_nxt = 0U;
    const std::uint32_t g_nxt = g + 128U;
    if (g_nxt < groups64) load_chunk(g_nxt, wc_nxt, s_nxt, b_nxt);

    const std::uint32_t k_off = g << 6U;
    if constexpr (kGrp32) {
      accum_half(wc_cur.lo, k_off, __uint_as_float(s_cur << 16U), __uint_as_float(b_cur << 16U),
                 acc);
      accum_half(wc_cur.hi, k_off + 32U, __uint_as_float(s_cur & ~0xFFFFU),
                 __uint_as_float(b_cur & ~0xFFFFU), acc);
    } else {
      const float sc = __uint_as_float(s_cur << 16U);
      const float bi = __uint_as_float(b_cur << 16U);
      accum_half(wc_cur.lo, k_off, sc, bi, acc);
      accum_half(wc_cur.hi, k_off + 32U, sc, bi, acc);
    }
    if (g_nxt < groups64) {
      wc_cur = wc_nxt;
      s_cur = s_nxt;
      b_cur = b_nxt;
    }
  }
  DecodePdlLc();

  __shared__ float red[4][kMaxRows];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) {
    if (static_cast<std::uint32_t>(r) < a.rows) {
      float sum = acc[r];
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, mask);
      }
      if (lane == 0U) red[warp][r] = sum;
    }
  }
  __syncthreads();
  if (tid == 0U) {
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      if (static_cast<std::uint32_t>(r) < a.rows) {
        const float sum = ((red[0][r] + red[1][r]) + (red[2][r] + red[3][r]));
        if constexpr (kBf16Out) {
          static_cast<__nv_bfloat16*>(
              a.y_bf16)[(static_cast<std::uint64_t>(r) * a.y_stride) + out] = __float2bfloat16(sum);
        } else {
          a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + out] = sum;
        }
      }
    }
  }
}

// W26A: Single-pass 8-lane sub-warp 256-bit streaming BF16-I/O kernel for short K <= 512
// (e.g. hc_up K=320, N=10240 -> 640 CTAs x 16 rows/CTA, kOuts=1). Issues weight loads
// before x SMEM staging + barrier so DRAM latency overlaps with x load, stages x_bf16
// (<= 4 KiB) + x_sum once per CTA in XOR-swizzled SMEM, uses LoadAffine256NoAlloc +
// AffineUnpack2F16.
template <bool kGrp32, bool kBf16Out, int kMaxRows>
__global__ void __launch_bounds__(128, 6) AffineBf16IoVec256ShortKKernel(const Args a) {
  __shared__ uint4 x_smem[kMaxRows][8][8];
  __shared__ float x_sum_smem[kMaxRows][16];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t out = (blockIdx.x * 16U) + sub_id;
  const std::uint32_t num_grps = a.w.k >> 6U;
  const bool row_active = (out < a.outputs);
  const bool lane_active = row_active && (sub_lane < num_grps);

  const std::uint32_t row = row_active ? (a.first + out) : 0U;
  const std::uint8_t* const w_row = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  const std::uint8_t* const s_row =
      a.w.scales + (static_cast<std::uint64_t>(row) * a.w.scale_row_bytes);
  const std::uint8_t* const b_row =
      a.w.biases != nullptr ? a.w.biases + (static_cast<std::uint64_t>(row) * a.w.scale_row_bytes)
                            : nullptr;

  if (lane_active && (sub_lane & 3U) == 0U) {
    asm volatile(
        "prefetch.global.L2 [%0];" ::"l"(w_row + (static_cast<std::uint64_t>(sub_lane) << 5U)));
    if (sub_lane == 0U) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(s_row));
      if (b_row != nullptr) asm volatile("prefetch.global.L2 [%0];" ::"l"(b_row));
    }
  }
  DecodePdlSync();

  // Issue weight/scale/bias loads immediately after DecodePdlSync() and BEFORE x_smem staging
  // + __syncthreads() so DRAM latency overlaps with x staging and the barrier.
  AffineVec256 wc;
  std::uint32_t s_bits = 0U;
  std::uint32_t b_bits = 0U;
  if (lane_active) {
    wc = LoadAffine256NoAlloc(w_row + (static_cast<std::uint64_t>(sub_lane) << 5U));
    if constexpr (kGrp32) {
      s_bits = reinterpret_cast<const std::uint32_t*>(s_row)[sub_lane];
      b_bits = (b_row != nullptr) ? reinterpret_cast<const std::uint32_t*>(b_row)[sub_lane] : 0U;
    } else {
      s_bits = reinterpret_cast<const std::uint16_t*>(s_row)[sub_lane];
      b_bits = (b_row != nullptr) ? reinterpret_cast<const std::uint16_t*>(b_row)[sub_lane] : 0U;
    }
  }

  const auto* const x_base = static_cast<const __nv_bfloat16*>(a.x_bf16);
  const std::uint32_t r_off = tid >> 6U;
  const std::uint32_t idx = tid & 63U;
  const std::uint32_t grp = idx >> 3U;
  const std::uint32_t vec = idx & 7U;
#pragma unroll
  for (int r0 = 0; r0 < kMaxRows; r0 += 2) {
    const std::uint32_t r = static_cast<std::uint32_t>(r0) + r_off;
    float s8 = 0.0f;
    if (r < a.rows && grp < num_grps) {
      const uint4 xv = *reinterpret_cast<const uint4*>(
          x_base + (static_cast<std::uint64_t>(r) * a.x_stride) + (idx * 8U));
      x_smem[r][grp][vec ^ grp] = xv;
      s8 = AffineSum8Bf16(xv);
    }
    s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
    s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
    if (r < a.rows && grp < num_grps && (vec & 3U) == 0U) {
      x_sum_smem[r][(grp << 1U) + (vec >> 2U)] = s8;
    }
  }
  __syncthreads();

  float acc[kMaxRows];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;

  if (lane_active) {
    auto compute_half = [&](int q_base, uint4 wv, float sc, float bi, std::uint32_t sum_idx) {
      float qd[kMaxRows];
#pragma unroll
      for (int r = 0; r < kMaxRows; ++r) qd[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const std::uint32_t word = (q == 0) ? wv.x : (q == 1) ? wv.y : (q == 2) ? wv.z : wv.w;
        const float2 p0 = AffineUnpack2F16(word);
        const float2 p1 = AffineUnpack2F16(word >> 4U);
        const float2 p2 = AffineUnpack2F16(word >> 8U);
        const float2 p3 = AffineUnpack2F16(word >> 12U);
        const std::uint32_t swz = (static_cast<std::uint32_t>(q_base + q)) ^ sub_lane;
#pragma unroll
        for (int r = 0; r < kMaxRows; ++r) {
          if (static_cast<std::uint32_t>(r) < a.rows) {
            const uint4 xv = x_smem[r][sub_lane][swz];
            const float4 xa =
                make_float4(__uint_as_float(xv.x << 16U), __uint_as_float(xv.x & ~0xFFFFU),
                            __uint_as_float(xv.y << 16U), __uint_as_float(xv.y & ~0xFFFFU));
            const float4 xb =
                make_float4(__uint_as_float(xv.z << 16U), __uint_as_float(xv.z & ~0xFFFFU),
                            __uint_as_float(xv.w << 16U), __uint_as_float(xv.w & ~0xFFFFU));
            float s0 = fmaf(p0.x, xa.x, 0.0f);
            float s1 = fmaf(p0.y, xb.x, 0.0f);
            s0 = fmaf(p1.x, xa.y, s0);
            s1 = fmaf(p1.y, xb.y, s1);
            s0 = fmaf(p2.x, xa.z, s0);
            s1 = fmaf(p2.y, xb.z, s1);
            s0 = fmaf(p3.x, xa.w, s0);
            s1 = fmaf(p3.y, xb.w, s1);
            qd[r] += s0 + s1;
          }
        }
      }
#pragma unroll
      for (int r = 0; r < kMaxRows; ++r) {
        if (static_cast<std::uint32_t>(r) < a.rows) {
          acc[r] = fmaf(sc, qd[r], fmaf(bi, x_sum_smem[r][sum_idx], acc[r]));
        }
      }
    };

    if constexpr (kGrp32) {
      compute_half(0, wc.lo, __uint_as_float(s_bits << 16U), __uint_as_float(b_bits << 16U),
                   sub_lane << 1U);
      compute_half(4, wc.hi, __uint_as_float(s_bits & ~0xFFFFU), __uint_as_float(b_bits & ~0xFFFFU),
                   (sub_lane << 1U) + 1U);
    } else {
      const float sc = __uint_as_float(s_bits << 16U);
      const float bi = __uint_as_float(b_bits << 16U);
      compute_half(0, wc.lo, sc, bi, sub_lane << 1U);
      compute_half(4, wc.hi, sc, bi, (sub_lane << 1U) + 1U);
    }
  }
  DecodePdlLc();

#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) {
    if (static_cast<std::uint32_t>(r) < a.rows) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], 4, 8);
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], 2, 8);
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], 1, 8);
      if (row_active && sub_lane == 0U) {
        if constexpr (kBf16Out) {
          static_cast<__nv_bfloat16*>(
              a.y_bf16)[(static_cast<std::uint64_t>(r) * a.y_stride) + out] =
              __float2bfloat16(acc[r]);
        } else {
          a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + out] = acc[r];
        }
      }
    }
  }
}

template <bool kGlu>
bool TryLaunchAffineQmmSmallM(const Args& a, Stream stream);
template <bool kGrp32, bool kBf16Out>
bool TryLaunchAffineQmmSmallMBf16Io(const Args& a, cudaStream_t s);

template <bool kGrp32, bool kBf16Out>
Status LaunchAffineBf16IoVec(const Args& a, cudaStream_t s) {
  if (TryLaunchAffineQmmSmallMBf16Io<kGrp32, kBf16Out>(a, s)) {
    return Launched("llmp.decode.affine_bf16_io_vec");
  }
  const bool vec256_ok =
      ((a.w.k & 63U) == 0U) && ((reinterpret_cast<std::uintptr_t>(a.w.data) & 31U) == 0U) &&
      ((a.w.row_bytes & 31U) == 0U) &&
      (!kGrp32 ||
       (((reinterpret_cast<std::uintptr_t>(a.w.scales) & 3U) == 0U) &&
        ((a.w.scale_row_bytes & 3U) == 0U) &&
        (a.w.biases == nullptr || ((reinterpret_cast<std::uintptr_t>(a.w.biases) & 3U) == 0U))));
  bool ok = false;
  if (vec256_ok && a.w.k > 512U) {
    const dim3 grid(a.outputs);
    if (a.rows == 1U) {
      ok = AffineLaunch<128U>(AffineBf16IoVec256SplitKKernel<kGrp32, kBf16Out, 1>, grid, 0U, s, 1U,
                              a);
    } else if (a.rows == 2U) {
      ok = AffineLaunch<128U>(AffineBf16IoVec256SplitKKernel<kGrp32, kBf16Out, 2>, grid, 0U, s, 1U,
                              a);
    } else {
      ok = AffineLaunch<128U>(AffineBf16IoVec256SplitKKernel<kGrp32, kBf16Out, 4>, grid, 0U, s, 1U,
                              a);
    }
    if (!ok) return std::unexpected("llmp.decode.affine_bf16_io_vec: launch failed");
    return Launched("llmp.decode.affine_bf16_io_vec");
  }
  if (vec256_ok && a.w.k > 0U && a.w.k <= 512U) {
    const dim3 grid(Blocks(a.outputs, 16U));
    if (a.rows == 1U) {
      ok = AffineLaunch<128U>(AffineBf16IoVec256ShortKKernel<kGrp32, kBf16Out, 1>, grid, 0U, s, 1U,
                              a);
    } else if (a.rows == 2U) {
      ok = AffineLaunch<128U>(AffineBf16IoVec256ShortKKernel<kGrp32, kBf16Out, 2>, grid, 0U, s, 1U,
                              a);
    } else {
      ok = AffineLaunch<128U>(AffineBf16IoVec256ShortKKernel<kGrp32, kBf16Out, 4>, grid, 0U, s, 1U,
                              a);
    }
    if (!ok) return std::unexpected("llmp.decode.affine_bf16_io_vec: launch failed");
    return Launched("llmp.decode.affine_bf16_io_vec");
  }
  const bool sub16 = (a.w.k <= 512U);
  const dim3 grid(Blocks(a.outputs, sub16 ? 16U : 4U));
  if (sub16) {
    if (a.rows == 1U) {
      ok = AffineLaunch<256U>(AffineBf16IoVecKernel<kGrp32, kBf16Out, true, 1>, grid, 0U, s, 1U, a);
    } else if (a.rows == 2U) {
      ok = AffineLaunch<256U>(AffineBf16IoVecKernel<kGrp32, kBf16Out, true, 2>, grid, 0U, s, 1U, a);
    } else {
      ok = AffineLaunch<256U>(AffineBf16IoVecKernel<kGrp32, kBf16Out, true, 4>, grid, 0U, s, 1U, a);
    }
  } else {
    if (a.rows == 1U) {
      ok =
          AffineLaunch<128U>(AffineBf16IoVecKernel<kGrp32, kBf16Out, false, 1>, grid, 0U, s, 1U, a);
    } else if (a.rows == 2U) {
      ok =
          AffineLaunch<128U>(AffineBf16IoVecKernel<kGrp32, kBf16Out, false, 2>, grid, 0U, s, 1U, a);
    } else {
      ok =
          AffineLaunch<128U>(AffineBf16IoVecKernel<kGrp32, kBf16Out, false, 4>, grid, 0U, s, 1U, a);
    }
  }
  if (!ok) return std::unexpected("llmp.decode.affine_bf16_io_vec: launch failed");
  return Launched("llmp.decode.affine_bf16_io_vec");
}

// Dynamic per-token symmetric INT8 activation quantization + vectorized multi-row
// dp4a and pipelined cp.async m16n8k32.s8 INT8 Tensor-Core kernels for
// fractional_q4 W4A8 (4-bit affine, group 256, F16 scale & fractional offset,
// decoded as (q + offset) * scale; matches qat_quantization_spec.json).
// Activation bytes are packed per 8 elements into (even_4, odd_4) int8x4 words,
// allowing aligned 16B uint4 dp4a loads AND 3-op SWAR signed-nibble unpacking
// (((w >> shift) & 0x0F0F0F0F) + 0x78787878) ^ 0x80808080 into m16n8k32.s8 with
// bit-exact integer recovery dot_u4 = dot_s8 + (sum_xq << 3).

inline constexpr int kFq4MmaBN = 128;
inline constexpr int kFq4MmaBK = 64;
inline constexpr int kFq4MmaBBytes = kFq4MmaBK / 2;  // 32B/row of 4-bit codes

__device__ __forceinline__ float FracQ4AccumGroup(float acc, float sg, float og, float sx,
                                                  std::int32_t dot_u4, std::int32_t sum_xq) {
  const float term = __fmaf_rn(og, __int2float_rn(sum_xq), __int2float_rn(dot_u4));
  return __fmaf_rn(__fmul_rn(sg, sx), term, acc);
}

__device__ __forceinline__ uint4 LoadFracQ4U4(const std::uint8_t* ptr, bool aligned16) {
  if (aligned16) return __ldg(reinterpret_cast<const uint4*>(ptr));
  const uint2 lo = __ldg(reinterpret_cast<const uint2*>(ptr));
  const uint2 hi = __ldg(reinterpret_cast<const uint2*>(ptr + 8U));
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
__device__ __forceinline__ std::int32_t FracQ4Dp4a32(uint4 w, uint4 xp0, uint4 xp1) {
  std::int32_t d = 0;
  d = __dp4a(static_cast<int>(w.x & 0x0F0F0F0FU), static_cast<int>(xp0.x), d);
  d = __dp4a(static_cast<int>((w.x >> 4U) & 0x0F0F0F0FU), static_cast<int>(xp0.y), d);
  d = __dp4a(static_cast<int>(w.y & 0x0F0F0F0FU), static_cast<int>(xp0.z), d);
  d = __dp4a(static_cast<int>((w.y >> 4U) & 0x0F0F0F0FU), static_cast<int>(xp0.w), d);
  d = __dp4a(static_cast<int>(w.z & 0x0F0F0F0FU), static_cast<int>(xp1.x), d);
  d = __dp4a(static_cast<int>((w.z >> 4U) & 0x0F0F0F0FU), static_cast<int>(xp1.y), d);
  d = __dp4a(static_cast<int>(w.w & 0x0F0F0F0FU), static_cast<int>(xp1.z), d);
  d = __dp4a(static_cast<int>((w.w >> 4U) & 0x0F0F0F0FU), static_cast<int>(xp1.w), d);
  return d;
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void FracQ4MmaS8(int (&d)[4], const std::uint32_t (&a)[4],
                                            std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint32_t FracQ4UnpackS8x4(std::uint32_t raw, std::uint32_t shift) {
  return (((raw >> shift) & 0x0F0F0F0FU) + 0x78787878U) ^ 0x80808080U;
}
#endif

__global__ void __launch_bounds__(256)
    QuantizeFracQ4G256A8Kernel(const float* __restrict__ x, std::uint64_t x_stride,
                               std::uint32_t rows, std::uint32_t k,
                               std::int32_t* __restrict__ x_packed_out,
                               std::int32_t* __restrict__ sum_xq_out, float* __restrict__ sx_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  __shared__ float s_max[8];
  __shared__ std::uint32_t s_bad[8];
  __shared__ float s_sx;
  __shared__ std::uint32_t s_row_bad;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t num_groups = k >> 8U;
  const std::uint32_t k_i32 = k >> 2U;

  for (std::uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float* const xr = x + (static_cast<std::uint64_t>(row) * x_stride);
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(xr) & 15U) == 0U;
    float local_max = 0.0f;
    bool local_bad = false;
    if (aligned16) {
      const auto* const xr4 = reinterpret_cast<const float4*>(xr);
      for (std::uint32_t i = tid; i < k_i32; i += 256U) {
        const float4 v = __ldg(xr4 + i);
        local_bad = local_bad || !(v.x == v.x && v.y == v.y && v.z == v.z && v.w == v.w) ||
                    isinf(v.x) || isinf(v.y) || isinf(v.z) || isinf(v.w);
        local_max =
            fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
      }
    } else {
      for (std::uint32_t i = tid; i < k; i += 256U) {
        const float v = __ldg(xr + i);
        local_bad = local_bad || !(v == v) || isinf(v);
        local_max = fmaxf(local_max, fabsf(v));
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, off));
    }
    const std::uint32_t wbad = __ballot_sync(0xFFFFFFFFU, local_bad);
    if (lane == 0U) {
      s_max[warp] = local_max;
      s_bad[warp] = wbad;
    }
    __syncthreads();
    if (warp == 0U) {
      float v = (lane < 8U) ? s_max[lane] : 0.0f;
      std::uint32_t b = (lane < 8U) ? s_bad[lane] : 0U;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, off));
        b |= __shfl_xor_sync(0xFFFFFFFFU, b, off);
      }
      if (lane == 0U) {
        if (b != 0U) {
          s_sx = __uint_as_float((0x7FU << 24U) | (0xC0U << 16U));
          s_row_bad = 1U;
        } else {
          const float raw_s = fmaxf(v / 127.0f, ldexpf(1.0f, -24));
          s_sx = __half2float(__float2half_rn(raw_s));
          s_row_bad = 0U;
        }
        sx_out[row] = s_sx;
      }
    }
    __syncthreads();
    const float sx = s_sx;
    const bool row_bad = s_row_bad != 0U;
    std::int32_t* const xp_row = x_packed_out + (static_cast<std::uint64_t>(row) * k_i32);
    std::int32_t* const sum_row = sum_xq_out + (static_cast<std::uint64_t>(row) * num_groups);

    for (std::uint32_t g = warp; g < num_groups; g += 8U) {
      const std::uint32_t xi = (g << 8U) + (lane << 3U);
      std::int32_t gsum = 0;
      std::uint32_t even_u = 0U;
      std::uint32_t odd_u = 0U;
      if (!row_bad) {
        float vals[8];
        if (aligned16) {
          const float4 v0 = __ldg(reinterpret_cast<const float4*>(xr + xi));
          const float4 v1 = __ldg(reinterpret_cast<const float4*>(xr + xi + 4U));
          vals[0] = v0.x;
          vals[1] = v0.y;
          vals[2] = v0.z;
          vals[3] = v0.w;
          vals[4] = v1.x;
          vals[5] = v1.y;
          vals[6] = v1.z;
          vals[7] = v1.w;
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) vals[j] = __ldg(xr + xi + static_cast<std::uint32_t>(j));
        }
        int q[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float qf = sx > 0.0f ? rintf(vals[j] / sx) : 0.0f;
          const int qi = max(-127, min(127, static_cast<int>(qf)));
          q[j] = qi;
          gsum += qi;
        }
        even_u = (static_cast<std::uint32_t>(q[0] & 0xFF)) |
                 (static_cast<std::uint32_t>(q[2] & 0xFF) << 8U) |
                 (static_cast<std::uint32_t>(q[4] & 0xFF) << 16U) |
                 (static_cast<std::uint32_t>(q[6] & 0xFF) << 24U);
        odd_u = (static_cast<std::uint32_t>(q[1] & 0xFF)) |
                (static_cast<std::uint32_t>(q[3] & 0xFF) << 8U) |
                (static_cast<std::uint32_t>(q[5] & 0xFF) << 16U) |
                (static_cast<std::uint32_t>(q[7] & 0xFF) << 24U);
      }
      *reinterpret_cast<int2*>(xp_row + (g << 6U) + (lane << 1U)) =
          make_int2(static_cast<int>(even_u), static_cast<int>(odd_u));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, off);
      }
      if (lane == 0U) sum_row[g] = gsum;
    }
    __syncthreads();
  }
#else
  (void)x;
  (void)x_stride;
  (void)rows;
  (void)k;
  (void)x_packed_out;
  (void)sum_xq_out;
  (void)sx_out;
#endif
}

template <int kMaxRows, bool kGlu, int kSubWarps>
__global__ void __launch_bounds__(kSubWarps * 8)
    FracQ4G256W4A8VecKernel(const Args a, const std::int32_t* __restrict__ x_packed,
                            const std::int32_t* __restrict__ sum_xq,
                            const float* __restrict__ sx_in) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  constexpr int kThreads = kSubWarps * 8;
  constexpr int kWarps = kThreads / 32;
  constexpr std::uint32_t kTileGroups = 4U;
  __shared__ __align__(16) std::uint32_t sm_xp[kMaxRows][kTileGroups * 64U];
  __shared__ std::int32_t sm_sum[kMaxRows][kTileGroups];
  __shared__ float sm_sx[kMaxRows];
  __shared__ std::uint32_t sm_bad[kMaxRows];
  __shared__ float sm_red[kWarps > 1 ? kWarps : 1];
  __shared__ std::uint32_t sm_red_bad[kWarps > 1 ? kWarps : 1];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t k = a.w.k;
  const std::uint32_t num_groups = k >> 8U;
  const std::uint32_t k_i32 = k >> 2U;

  if (x_packed != nullptr) {
    if (tid < a.rows) {
      const float sxv = __ldg(sx_in + tid);
      sm_sx[tid] = sxv;
      sm_bad[tid] = !(sxv == sxv) ? 1U : 0U;
    }
  } else {
    for (std::uint32_t r = 0U; r < a.rows; ++r) {
      const float* const xr = a.x + (static_cast<std::uint64_t>(r) * a.x_stride);
      float lmax = 0.0f;
      bool lbad = false;
      for (std::uint32_t i = tid; i < k; i += static_cast<std::uint32_t>(kThreads)) {
        const float v = __ldg(xr + i);
        lbad = lbad || !(v == v) || isinf(v);
        lmax = fmaxf(lmax, fabsf(v));
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFU, lmax, off));
      }
      const std::uint32_t wb = __ballot_sync(0xFFFFFFFFU, lbad);
      if constexpr (kWarps == 1) {
        if (tid == 0U) {
          if (wb != 0U) {
            sm_sx[r] = __uint_as_float((0x7FU << 24U) | (0xC0U << 16U));
            sm_bad[r] = 1U;
          } else {
            const float raw_s = fmaxf(lmax / 127.0f, ldexpf(1.0f, -24));
            sm_sx[r] = __half2float(__float2half_rn(raw_s));
            sm_bad[r] = 0U;
          }
        }
      } else {
        if (lane == 0U) {
          sm_red[warp] = lmax;
          sm_red_bad[warp] = wb;
        }
        __syncthreads();
        if (warp == 0U) {
          float v = (lane < static_cast<std::uint32_t>(kWarps)) ? sm_red[lane] : 0.0f;
          std::uint32_t b = (lane < static_cast<std::uint32_t>(kWarps)) ? sm_red_bad[lane] : 0U;
#pragma unroll
          for (int off = kWarps / 2; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, off));
            b |= __shfl_xor_sync(0xFFFFFFFFU, b, off);
          }
          if (lane == 0U) {
            if (b != 0U) {
              sm_sx[r] = __uint_as_float((0x7FU << 24U) | (0xC0U << 16U));
              sm_bad[r] = 1U;
            } else {
              const float raw_s = fmaxf(v / 127.0f, ldexpf(1.0f, -24));
              sm_sx[r] = __half2float(__float2half_rn(raw_s));
              sm_bad[r] = 0U;
            }
          }
        }
        __syncthreads();
      }
    }
  }
  __syncthreads();

  const std::uint32_t out_row = (blockIdx.x * static_cast<std::uint32_t>(kSubWarps)) + sub_id;
  const bool row_active = out_row < a.outputs;
  const std::uint32_t r_w1 = row_active ? (a.first + out_row) : 0U;
  const std::uint8_t* const w1_row = a.w.data + (static_cast<std::uint64_t>(r_w1) * a.w.row_bytes);
  const auto* const s1_row = reinterpret_cast<const unsigned short*>(
      a.w.scales + (static_cast<std::uint64_t>(r_w1) * a.w.scale_row_bytes));
  const auto* const o1_row = reinterpret_cast<const unsigned short*>(
      a.w.biases + (static_cast<std::uint64_t>(r_w1) * a.w.scale_row_bytes));
  const bool w1_align16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.row_bytes) & 15U) == 0U;

  const std::uint32_t r_w2 = (kGlu && row_active) ? (a.first2 + out_row) : 0U;
  const std::uint8_t* const w2_row =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(r_w2) * a.w2.row_bytes)) : nullptr;
  const auto* const s2_row =
      kGlu ? reinterpret_cast<const unsigned short*>(
                 a.w2.scales + (static_cast<std::uint64_t>(r_w2) * a.w2.scale_row_bytes))
           : nullptr;
  const auto* const o2_row =
      kGlu ? reinterpret_cast<const unsigned short*>(
                 a.w2.biases + (static_cast<std::uint64_t>(r_w2) * a.w2.scale_row_bytes))
           : nullptr;
  const bool w2_align16 =
      kGlu && (((reinterpret_cast<std::uintptr_t>(a.w2.data) | a.w2.row_bytes) & 15U) == 0U);

  float acc1[kMaxRows];
  float acc2[kGlu ? kMaxRows : 1];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) {
    acc1[r] = 0.0f;
    if constexpr (kGlu) acc2[r] = 0.0f;
  }

  const std::uint32_t sub_mask = 0xFFU << (tid & 24U);
  for (std::uint32_t g0 = 0U; g0 < num_groups; g0 += kTileGroups) {
    const std::uint32_t tile_g = min(kTileGroups, num_groups - g0);
    if (x_packed != nullptr) {
      const std::uint32_t u4_count = tile_g * 16U;
      for (std::uint32_t r = 0U; r < a.rows; ++r) {
        const auto* const src_u4 = reinterpret_cast<const uint4*>(
            x_packed + (static_cast<std::uint64_t>(r) * k_i32) + (g0 << 6U));
        auto* const dst_u4 = reinterpret_cast<uint4*>(sm_xp[r]);
        for (std::uint32_t i = tid; i < u4_count; i += static_cast<std::uint32_t>(kThreads)) {
          dst_u4[i] = __ldg(src_u4 + i);
        }
        if (tid < tile_g) {
          sm_sum[r][tid] = __ldg(sum_xq + (static_cast<std::uint64_t>(r) * num_groups) + g0 + tid);
        }
      }
    } else {
      for (std::uint32_t r = 0U; r < a.rows; ++r) {
        const float* const xr = a.x + (static_cast<std::uint64_t>(r) * a.x_stride);
        const float sx = sm_sx[r];
        const bool bad = sm_bad[r] != 0U;
        for (std::uint32_t gg = warp; gg < tile_g; gg += static_cast<std::uint32_t>(kWarps)) {
          const std::uint32_t xi = ((g0 + gg) << 8U) + (lane << 3U);
          std::int32_t gsum = 0;
          std::uint32_t even_u = 0U;
          std::uint32_t odd_u = 0U;
          if (!bad) {
            int q[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const float v = __ldg(xr + xi + static_cast<std::uint32_t>(j));
              const float qf = sx > 0.0f ? rintf(v / sx) : 0.0f;
              const int qi = max(-127, min(127, static_cast<int>(qf)));
              q[j] = qi;
              gsum += qi;
            }
            even_u = (static_cast<std::uint32_t>(q[0] & 0xFF)) |
                     (static_cast<std::uint32_t>(q[2] & 0xFF) << 8U) |
                     (static_cast<std::uint32_t>(q[4] & 0xFF) << 16U) |
                     (static_cast<std::uint32_t>(q[6] & 0xFF) << 24U);
            odd_u = (static_cast<std::uint32_t>(q[1] & 0xFF)) |
                    (static_cast<std::uint32_t>(q[3] & 0xFF) << 8U) |
                    (static_cast<std::uint32_t>(q[5] & 0xFF) << 16U) |
                    (static_cast<std::uint32_t>(q[7] & 0xFF) << 24U);
          }
          sm_xp[r][(gg << 6U) + (lane << 1U)] = even_u;
          sm_xp[r][(gg << 6U) + (lane << 1U) + 1U] = odd_u;
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, off);
          }
          if (lane == 0U) sm_sum[r][gg] = gsum;
        }
      }
    }
    __syncthreads();

    if (row_active) {
      for (std::uint32_t gg = 0U; gg < tile_g; ++gg) {
        const std::uint32_t g = g0 + gg;
        const uint4 w1 = LoadFracQ4U4(
            w1_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U), w1_align16);
        const float sg1 = __half2float(__ushort_as_half(__ldg(s1_row + g)));
        const float og1 = __half2float(__ushort_as_half(__ldg(o1_row + g)));
        uint4 w2 = make_uint4(0U, 0U, 0U, 0U);
        float sg2 = 0.0f;
        float og2 = 0.0f;
        if constexpr (kGlu) {
          w2 = LoadFracQ4U4(w2_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U),
                            w2_align16);
          sg2 = __half2float(__ushort_as_half(__ldg(s2_row + g)));
          og2 = __half2float(__ushort_as_half(__ldg(o2_row + g)));
        }
#pragma unroll
        for (int r = 0; r < kMaxRows; ++r) {
          if (static_cast<std::uint32_t>(r) < a.rows) {
            const auto* const xpr = &sm_xp[r][(gg << 6U) + (sub_lane << 3U)];
            const uint4 xp0 = *reinterpret_cast<const uint4*>(xpr);
            const uint4 xp1 = *reinterpret_cast<const uint4*>(xpr + 4U);
            std::int32_t d1 = FracQ4Dp4a32(w1, xp0, xp1);
            d1 += __shfl_down_sync(sub_mask, d1, 4, 8);
            d1 += __shfl_down_sync(sub_mask, d1, 2, 8);
            d1 += __shfl_down_sync(sub_mask, d1, 1, 8);
            if (sub_lane == 0U) {
              acc1[r] = FracQ4AccumGroup(acc1[r], sg1, og1, sm_sx[r], d1, sm_sum[r][gg]);
            }
            if constexpr (kGlu) {
              std::int32_t d2 = FracQ4Dp4a32(w2, xp0, xp1);
              d2 += __shfl_down_sync(sub_mask, d2, 4, 8);
              d2 += __shfl_down_sync(sub_mask, d2, 2, 8);
              d2 += __shfl_down_sync(sub_mask, d2, 1, 8);
              if (sub_lane == 0U) {
                acc2[r] = FracQ4AccumGroup(acc2[r], sg2, og2, sm_sx[r], d2, sm_sum[r][gg]);
              }
            }
          }
        }
      }
    }
    if (g0 + kTileGroups < num_groups) __syncthreads();
  }

  if (row_active && sub_lane == 0U) {
    const float rs1 = RowScale(a.w, r_w1);
    const float rs2 = kGlu ? RowScale(a.w2, r_w2) : 1.0f;
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      if (static_cast<std::uint32_t>(r) < a.rows) {
        float v = acc1[r] * rs1;
        if constexpr (kGlu) {
          v = Glu(a.glu, v, acc2[r] * rs2, a.limit, a.up_limit);
        } else {
          if (a.c != nullptr) {
            v += a.c[(static_cast<std::uint64_t>(r) * a.c_stride) + out_row];
          }
          if (a.relu2) {
            const float p = fmaxf(v, 0.0f);
            v = p * p;
          }
        }
        a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + out_row] = v;
      }
    }
  }
#else
  (void)a;
  (void)x_packed;
  (void)sum_xq;
  (void)sx_in;
#endif
}

template <int kMaxRows>
__global__ void __launch_bounds__(128)
    FracQ4G256W4A8VecMultiKernel(const MultiArgs ma, const std::int32_t* __restrict__ x_packed,
                                 const std::int32_t* __restrict__ sum_xq,
                                 const float* __restrict__ sx_in) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  constexpr int kSubWarps = 16;
  constexpr int kThreads = 128;
  constexpr std::uint32_t kTileGroups = 4U;
  __shared__ __align__(16) std::uint32_t sm_xp[kMaxRows][kTileGroups * 64U];
  __shared__ std::int32_t sm_sum[kMaxRows][kTileGroups];
  __shared__ float sm_sx[kMaxRows];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t k = ma.w[0].k;
  const std::uint32_t num_groups = k >> 8U;
  const std::uint32_t k_i32 = k >> 2U;

  if (tid < ma.rows) {
    sm_sx[tid] = __ldg(sx_in + tid);
  }
  __syncthreads();

  const std::uint32_t v_out = (blockIdx.x * static_cast<std::uint32_t>(kSubWarps)) + sub_id;
  std::uint32_t proj = ma.num_projs;
  std::uint32_t local_out = 0U;
  std::uint32_t base_out = 0U;
#pragma unroll
  for (std::uint32_t p = 0U; p < kMaxMultiProjs; ++p) {
    if (p < ma.num_projs) {
      const std::uint32_t n = ma.outputs[p];
      if (v_out >= base_out && v_out < base_out + n) {
        proj = p;
        local_out = v_out - base_out;
      }
      base_out += n;
    }
  }
  const bool row_active = proj < ma.num_projs;
  const Operand w = row_active ? ma.w[proj] : ma.w[0];
  const std::uint32_t r_w = row_active ? (ma.first[proj] + local_out) : 0U;
  const std::uint8_t* const w_row = w.data + (static_cast<std::uint64_t>(r_w) * w.row_bytes);
  const auto* const s_row = reinterpret_cast<const unsigned short*>(
      w.scales + (static_cast<std::uint64_t>(r_w) * w.scale_row_bytes));
  const auto* const o_row = reinterpret_cast<const unsigned short*>(
      w.biases + (static_cast<std::uint64_t>(r_w) * w.scale_row_bytes));
  const bool w_align16 = ((reinterpret_cast<std::uintptr_t>(w.data) | w.row_bytes) & 15U) == 0U;

  float acc[kMaxRows];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;

  const std::uint32_t sub_mask = 0xFFU << (tid & 24U);
  for (std::uint32_t g0 = 0U; g0 < num_groups; g0 += kTileGroups) {
    const std::uint32_t tile_g = min(kTileGroups, num_groups - g0);
    const std::uint32_t u4_count = tile_g * 16U;
    for (std::uint32_t r = 0U; r < ma.rows; ++r) {
      const auto* const src_u4 = reinterpret_cast<const uint4*>(
          x_packed + (static_cast<std::uint64_t>(r) * k_i32) + (g0 << 6U));
      auto* const dst_u4 = reinterpret_cast<uint4*>(sm_xp[r]);
      for (std::uint32_t i = tid; i < u4_count; i += static_cast<std::uint32_t>(kThreads)) {
        dst_u4[i] = __ldg(src_u4 + i);
      }
      if (tid < tile_g) {
        sm_sum[r][tid] = __ldg(sum_xq + (static_cast<std::uint64_t>(r) * num_groups) + g0 + tid);
      }
    }
    __syncthreads();

    if (row_active) {
      for (std::uint32_t gg = 0U; gg < tile_g; ++gg) {
        const std::uint32_t g = g0 + gg;
        const uint4 wv = LoadFracQ4U4(
            w_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U), w_align16);
        const float sg = __half2float(__ushort_as_half(__ldg(s_row + g)));
        const float og = __half2float(__ushort_as_half(__ldg(o_row + g)));
#pragma unroll
        for (int r = 0; r < kMaxRows; ++r) {
          if (static_cast<std::uint32_t>(r) < ma.rows) {
            const auto* const xpr = &sm_xp[r][(gg << 6U) + (sub_lane << 3U)];
            const uint4 xp0 = *reinterpret_cast<const uint4*>(xpr);
            const uint4 xp1 = *reinterpret_cast<const uint4*>(xpr + 4U);
            std::int32_t d = FracQ4Dp4a32(wv, xp0, xp1);
            d += __shfl_down_sync(sub_mask, d, 4, 8);
            d += __shfl_down_sync(sub_mask, d, 2, 8);
            d += __shfl_down_sync(sub_mask, d, 1, 8);
            if (sub_lane == 0U) {
              acc[r] = FracQ4AccumGroup(acc[r], sg, og, sm_sx[r], d, sm_sum[r][gg]);
            }
          }
        }
      }
    }
    if (g0 + kTileGroups < num_groups) __syncthreads();
  }

  if (row_active && sub_lane == 0U) {
    const float rs = RowScale(w, r_w);
    float* const y_dst = ma.y[proj];
    const std::uint64_t y_str = ma.y_stride[proj];
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      if (static_cast<std::uint32_t>(r) < ma.rows) {
        y_dst[(static_cast<std::uint64_t>(r) * y_str) + local_out] = acc[r] * rs;
      }
    }
  }
#else
  (void)ma;
  (void)x_packed;
  (void)sum_xq;
  (void)sx_in;
#endif
}

template <int kBM, int kStages>
constexpr std::uint32_t FracQ4MmaSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kFq4MmaBK) +
                                    (kStages * kFq4MmaBN * kFq4MmaBBytes) +
                                    (kStages * kFq4MmaBN * sizeof(std::uint32_t)) +
                                    (kStages * kBM * sizeof(std::int32_t)) + (kBM * sizeof(float)));
}

// Pipelined cp.async m16n8k32.s8 INT8 Tensor-Core kernel for fractional_q4 W4A8.
// For kGlu, each warp's 32 SMEM B rows hold 16 gate rows (nt = 0, 1) followed
// by the corresponding 16 up rows (nt = 2, 3) so SwiGLU/GeGLU fuses purely in
// registers with a single accumulator set and zero register spills at kBM = 128.
template <int kBM, int kStages, bool kGlu>
__global__ void __launch_bounds__(256, (kBM == 128) ? 1 : 2)
    FracQ4G256W4A8MmaKernel(const Args a, const std::uint8_t* __restrict__ x_packed_bytes,
                            const std::int32_t* __restrict__ sum_xq,
                            const float* __restrict__ sx_in, const std::uint32_t l2_group) {
  static_assert(kBM == 32 || kBM == 64 || kBM == 128);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kThreads = 256;
  constexpr int kWarpsM = 2;
  constexpr int kWarpRows = kBM / kWarpsM;
  constexpr int kMt = kWarpRows / 16;
  constexpr int kNt = (kFq4MmaBN / 4) / 8;  // 4
  constexpr std::uint32_t kTileOut = kGlu ? (kFq4MmaBN / 2U) : kFq4MmaBN;

  extern __shared__ uint4 frac_q4_mma_smem[];
  auto* const as_base = reinterpret_cast<std::uint8_t*>(frac_q4_mma_smem);
  std::uint8_t* const bc_base = as_base + (kStages * kBM * kFq4MmaBK);
  auto* const sb_base =
      reinterpret_cast<std::uint32_t*>(bc_base + (kStages * kFq4MmaBN * kFq4MmaBBytes));
  auto* const asum_base = reinterpret_cast<std::int32_t*>(sb_base + (kStages * kFq4MmaBN));
  auto* const asx_base = reinterpret_cast<float*>(asum_base + (kStages * kBM));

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
  const std::uint32_t n0 = tile_n * kTileOut;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;
  const std::uint32_t wn = warp_id & 3U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t k = a.w.k;
  const std::uint32_t steps = k / kFq4MmaBK;
  const std::uint32_t num_groups = k >> 8U;

  if (tid < static_cast<std::uint32_t>(kBM)) {
    asx_base[tid] = (m0 + tid < a.rows) ? __ldg(sx_in + m0 + tid) : 0.0f;
  }

  const bool w1_align16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.row_bytes) & 15U) == 0U;
  const bool w2_align16 =
      kGlu && (((reinterpret_cast<std::uintptr_t>(a.w2.data) | a.w2.row_bytes) & 15U) == 0U);

  const std::uint32_t row_b_base = (wn * 32U) + g;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kWarpRows)) + (lane & 15U);
  const std::uint32_t lane_c16 = lane >> 4U;
  const std::uint32_t a_swz = (a_row_base >> 1U) & 3U;
  const std::uint32_t b_swz = (row_b_base >> 2U) & 1U;

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kFq4MmaBK;
    const std::uint32_t grp = st >> 2U;
    std::uint8_t* const as = as_base + (stage * kBM * kFq4MmaBK);
    std::uint8_t* const bc = bc_base + (stage * kFq4MmaBN * kFq4MmaBBytes);

    constexpr int kAChunks = (kBM * kFq4MmaBK) / 16;
    for (int idx = static_cast<int>(tid); idx < kAChunks; idx += kThreads) {
      const std::uint32_t ar = static_cast<std::uint32_t>(idx) >> 2U;
      const std::uint32_t ac16 = static_cast<std::uint32_t>(idx) & 3U;
      const std::uint32_t swz = ac16 ^ ((ar >> 1U) & 3U);
      std::uint8_t* const dst = as + (ar * kFq4MmaBK) + (swz * 16U);
      if (m0 + ar < a.rows) {
        CpAsync16(dst,
                  x_packed_bytes + (static_cast<std::uint64_t>(m0 + ar) * k) + k0 + (ac16 * 16U));
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
      }
    }

    constexpr int kBChunks = (kFq4MmaBN * kFq4MmaBBytes) / 16;  // 256
#pragma unroll
    for (int bi = 0; bi < kBChunks / kThreads; ++bi) {
      const std::uint32_t idx = static_cast<std::uint32_t>(bi * kThreads) + tid;
      const std::uint32_t br = idx >> 1U;
      const std::uint32_t bc16 = idx & 1U;
      const std::uint32_t swz = bc16 ^ ((br >> 2U) & 1U);
      const bool b_up = kGlu && ((br & 16U) != 0U);
      const std::uint32_t bn = kGlu ? (n0 + ((br >> 5U) * 16U) + (br & 15U)) : (n0 + br);
      const Operand& bw = b_up ? a.w2 : a.w;
      const std::uint32_t b_first = b_up ? a.first2 : a.first;
      const bool bw_align16 = b_up ? w2_align16 : w1_align16;
      std::uint8_t* const dst = bc + (br * kFq4MmaBBytes) + (swz * 16U);
      if (bn < a.outputs) {
        const std::uint8_t* const src = bw.data +
                                        (static_cast<std::uint64_t>(b_first + bn) * bw.row_bytes) +
                                        (k0 >> 1U) + (bc16 * 16U);
        if (bw_align16) {
          CpAsync16(dst, src);
        } else {
          *reinterpret_cast<uint4*>(dst) = LoadFracQ4U4(src, false);
        }
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
      }
    }
    CpAsyncCommit();

    if ((st & 3U) == 3U) {
      std::uint32_t* const sb = sb_base + (stage * kFq4MmaBN);
      if (tid < static_cast<std::uint32_t>(kFq4MmaBN)) {
        const bool sb_up = kGlu && ((tid & 16U) != 0U);
        const std::uint32_t bn = kGlu ? (n0 + ((tid >> 5U) * 16U) + (tid & 15U)) : (n0 + tid);
        const Operand& sw = sb_up ? a.w2 : a.w;
        const std::uint32_t s_first = sb_up ? a.first2 : a.first;
        std::uint32_t p = 0U;
        if (bn < a.outputs) {
          const std::uint64_t off =
              (static_cast<std::uint64_t>(s_first + bn) * sw.scale_row_bytes) + (grp * 2U);
          const std::uint32_t sv = __ldg(reinterpret_cast<const unsigned short*>(sw.scales + off));
          const std::uint32_t ov = __ldg(reinterpret_cast<const unsigned short*>(sw.biases + off));
          p = sv | (ov << 16U);
        }
        sb[tid] = p;
      }
      if (tid < static_cast<std::uint32_t>(kBM)) {
        asum_base[(stage * kBM) + tid] =
            (m0 + tid < a.rows)
                ? __ldg(sum_xq + (static_cast<std::uint64_t>(m0 + tid) * num_groups) + grp)
                : 0;
      }
    }
  };

  float facc[kMt][kNt][4];
  int iacc[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        facc[mt][nt][l] = 0.0f;
      }

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_loads(static_cast<std::uint32_t>(s), s);
    } else {
      CpAsyncCommit();
    }
  }

  const std::uint32_t shift = (q & 1U) * 4U;

  for (std::uint32_t st = 0U; st < steps; ++st) {
    CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    if (nxt_st < steps) {
      issue_loads(nxt_st, static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages)));
    } else {
      CpAsyncCommit();
    }

    if ((st & 3U) == 0U) {
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
          for (int l = 0; l < 4; ++l) {
            iacc[mt][nt][l] = 0;
          }
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const std::uint8_t* const a_cur = as_base + (cur * kBM * kFq4MmaBK);
    const std::uint8_t* const bc_cur = bc_base + (cur * kFq4MmaBN * kFq4MmaBBytes);

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const std::uint32_t s_c16 = ((static_cast<std::uint32_t>(kk) * 2U) + lane_c16) ^ a_swz;
      std::uint32_t af[2][4];
      LdMatrix4(af[0], a_cur + (a_row_base * kFq4MmaBK) + (s_c16 * 16U));
      std::uint32_t b_0[kNt];
      std::uint32_t b_1[kNt];
      const std::uint32_t swz_b = static_cast<std::uint32_t>(kk) ^ b_swz;
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t rb = row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
        const auto* const wp =
            reinterpret_cast<const std::uint32_t*>(bc_cur + (rb * kFq4MmaBBytes) + (swz_b * 16U));
        b_0[nt] = FracQ4UnpackS8x4(wp[q >> 1U], shift);
        b_1[nt] = FracQ4UnpackS8x4(wp[2U + (q >> 1U)], shift);
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          LdMatrix4(af[(mt + 1) & 1],
                    a_cur +
                        ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kFq4MmaBK) +
                        (s_c16 * 16U));
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          FracQ4MmaS8(iacc[mt][nt], af[mt & 1], b_0[nt], b_1[nt]);
        }
      }
    }

    if ((st & 3U) == 3U) {
      const std::uint32_t* const sb_cur = sb_base + (cur * kFq4MmaBN);
      const std::int32_t* const asum_cur = asum_base + (cur * kBM);
      float2 sg[kNt];
      float2 og[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t cl = (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        const std::uint32_t p0 = sb_cur[cl];
        const std::uint32_t p1 = sb_cur[cl + 1U];
        sg[nt] = make_float2(__half2float(__ushort_as_half(static_cast<unsigned short>(p0))),
                             __half2float(__ushort_as_half(static_cast<unsigned short>(p1))));
        og[nt] =
            make_float2(__half2float(__ushort_as_half(static_cast<unsigned short>(p0 >> 16U))),
                        __half2float(__ushort_as_half(static_cast<unsigned short>(p1 >> 16U))));
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 = (wm * static_cast<std::uint32_t>(kWarpRows)) +
                                 (static_cast<std::uint32_t>(mt) * 16U) + g;
        const float sx0 = asx_base[r0];
        const float sx1 = asx_base[r0 + 8U];
        const std::int32_t sum0 = asum_cur[r0];
        const std::int32_t sum1 = asum_cur[r0 + 8U];
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          facc[mt][nt][0] = FracQ4AccumGroup(facc[mt][nt][0], sg[nt].x, og[nt].x, sx0,
                                             iacc[mt][nt][0] + (sum0 << 3), sum0);
          facc[mt][nt][1] = FracQ4AccumGroup(facc[mt][nt][1], sg[nt].y, og[nt].y, sx0,
                                             iacc[mt][nt][1] + (sum0 << 3), sum0);
          facc[mt][nt][2] = FracQ4AccumGroup(facc[mt][nt][2], sg[nt].x, og[nt].x, sx1,
                                             iacc[mt][nt][2] + (sum1 << 3), sum1);
          facc[mt][nt][3] = FracQ4AccumGroup(facc[mt][nt][3], sg[nt].y, og[nt].y, sx1,
                                             iacc[mt][nt][3] + (sum1 << 3), sum1);
        }
      }
    }
  }
  CpAsyncWait<0>();

  auto store_one = [&](std::uint32_t row_out, std::uint32_t col, float v1, float v2) {
    if (row_out >= a.rows || col >= a.outputs) return;
    float out = v1 * RowScale(a.w, a.first + col);
    if constexpr (kGlu) {
      out = Glu(a.glu, out, v2 * RowScale(a.w2, a.first2 + col), a.limit, a.up_limit);
    } else {
      if (a.c != nullptr) {
        out += a.c[(static_cast<std::uint64_t>(row_out) * a.c_stride) + col];
      }
      if (a.relu2) {
        const float p = fmaxf(out, 0.0f);
        out = p * p;
      }
    }
    a.y[(static_cast<std::uint64_t>(row_out) * a.y_stride) + col] = out;
  };

#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kWarpRows)) +
                             (static_cast<std::uint32_t>(mt) * 16U) + g;
    if constexpr (kGlu) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const std::uint32_t col =
            n0 + (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        store_one(r0, col, facc[mt][nt][0], facc[mt][nt + 2][0]);
        store_one(r0, col + 1U, facc[mt][nt][1], facc[mt][nt + 2][1]);
        store_one(r0 + 8U, col, facc[mt][nt][2], facc[mt][nt + 2][2]);
        store_one(r0 + 8U, col + 1U, facc[mt][nt][3], facc[mt][nt + 2][3]);
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t col =
            n0 + (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        store_one(r0, col, facc[mt][nt][0], 0.0f);
        store_one(r0, col + 1U, facc[mt][nt][1], 0.0f);
        store_one(r0 + 8U, col, facc[mt][nt][2], 0.0f);
        store_one(r0 + 8U, col + 1U, facc[mt][nt][3], 0.0f);
      }
    }
  }
#else
  (void)a;
  (void)x_packed_bytes;
  (void)sum_xq;
  (void)sx_in;
  (void)l2_group;
#endif
}

// Vectorized F32 SMEM-staged decode/verify kernels for W4A16 fractional_q4
// (i8_inputs == false, fractional_offset == true, group == 256, rows <= 16),
// e.g. Muse 1.5 int4-drafter. Padded 8x36 SMEM layout gives bank-conflict-free
// LDS.128 float4 activation reads across all 8 sub-warp lanes with 128-byte
// coalesced uint4 weight loads and 0.0F bit-for-bit row invariance.
bool FracQ4G256W4A16F32Fits(const Operand& w) {
  return w.bits == 4U && w.group == 256U && (w.scale_type & kAffineScaleElement) == 1U &&
         (w.scale_type & kAffineZeroPoint) == 0U && (w.scale_type & kAffineF16Tiles) == 0U &&
         (w.scale_type & kAffineFractionalOffset) != 0U && (w.scale_type & kAffineI8Inputs) == 0U &&
         w.data != nullptr && w.scales != nullptr && w.biases != nullptr &&
         w.input_order == nullptr && w.k >= 256U && (w.k % 256U) == 0U &&
         ((reinterpret_cast<std::uintptr_t>(w.data) | w.row_bytes) & 7U) == 0U &&
         ((reinterpret_cast<std::uintptr_t>(w.scales) | reinterpret_cast<std::uintptr_t>(w.biases) |
           w.scale_row_bytes) &
          1U) == 0U;
}

__device__ __forceinline__ void FracQ4DotF32Word(std::uint32_t w8, float4 x0, float4 x1,
                                                 float& qdot) {
  qdot = __fmaf_rn(static_cast<float>(w8 & 15U), x0.x, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 4U) & 15U), x0.y, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 8U) & 15U), x0.z, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 12U) & 15U), x0.w, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 16U) & 15U), x1.x, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 20U) & 15U), x1.y, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 24U) & 15U), x1.z, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 28U) & 15U), x1.w, qdot);
}

__device__ __forceinline__ float FracQ4SumF32_8(float4 x0, float4 x1) {
  return __fadd_rn(__fadd_rn(__fadd_rn(x0.x, x0.y), __fadd_rn(x0.z, x0.w)),
                   __fadd_rn(__fadd_rn(x1.x, x1.y), __fadd_rn(x1.z, x1.w)));
}

template <int kMaxRows, bool kGlu, int kSubWarps>
__global__ void __launch_bounds__(kSubWarps * 8) FracQ4G256W4A16F32VecKernel(const Args a) {
  constexpr int kThreads = kSubWarps * 8;
  __shared__ __align__(16) float sm_x[kMaxRows][8][36];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t num_groups = a.w.k >> 8U;

  const std::uint32_t out_row = (blockIdx.x * static_cast<std::uint32_t>(kSubWarps)) + sub_id;
  const bool row_active = out_row < a.outputs;
  const std::uint32_t r_w1 = row_active ? (a.first + out_row) : 0U;
  const std::uint8_t* const w1_row = a.w.data + (static_cast<std::uint64_t>(r_w1) * a.w.row_bytes);
  const auto* const s1_row = reinterpret_cast<const unsigned short*>(
      a.w.scales + (static_cast<std::uint64_t>(r_w1) * a.w.scale_row_bytes));
  const auto* const o1_row = reinterpret_cast<const unsigned short*>(
      a.w.biases + (static_cast<std::uint64_t>(r_w1) * a.w.scale_row_bytes));
  const bool w1_align16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.row_bytes) & 15U) == 0U;

  const std::uint32_t r_w2 = (kGlu && row_active) ? (a.first2 + out_row) : 0U;
  const std::uint8_t* const w2_row =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(r_w2) * a.w2.row_bytes)) : nullptr;
  const auto* const s2_row =
      kGlu ? reinterpret_cast<const unsigned short*>(
                 a.w2.scales + (static_cast<std::uint64_t>(r_w2) * a.w2.scale_row_bytes))
           : nullptr;
  const auto* const o2_row =
      kGlu ? reinterpret_cast<const unsigned short*>(
                 a.w2.biases + (static_cast<std::uint64_t>(r_w2) * a.w2.scale_row_bytes))
           : nullptr;
  const bool w2_align16 =
      kGlu && (((reinterpret_cast<std::uintptr_t>(a.w2.data) | a.w2.row_bytes) & 15U) == 0U);

  float acc1[kMaxRows];
  float acc2[kGlu ? kMaxRows : 1];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) {
    acc1[r] = 0.0f;
    if constexpr (kGlu) acc2[r] = 0.0f;
  }

  const std::uint32_t sub_mask = 0xFFU << (tid & 24U);
  for (std::uint32_t g = 0U; g < num_groups; ++g) {
    for (std::uint32_t r = 0U; r < a.rows; ++r) {
      const float* const xr = a.x + (static_cast<std::uint64_t>(r) * a.x_stride) + (g << 8U);
      const bool x_align16 = (reinterpret_cast<std::uintptr_t>(xr) & 15U) == 0U;
      for (std::uint32_t i = tid; i < 64U; i += static_cast<std::uint32_t>(kThreads)) {
        const std::uint32_t seg = i >> 3U;
        const std::uint32_t off = (i & 7U) << 2U;
        float4 v;
        if (x_align16) {
          v = __ldg(reinterpret_cast<const float4*>(xr) + i);
        } else {
          const std::uint32_t base = i << 2U;
          v = make_float4(__ldg(xr + base), __ldg(xr + base + 1U), __ldg(xr + base + 2U),
                          __ldg(xr + base + 3U));
        }
        *reinterpret_cast<float4*>(&sm_x[r][seg][off]) = v;
      }
    }
    __syncthreads();

    if (row_active) {
      const uint4 w1 = LoadFracQ4U4(
          w1_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U), w1_align16);
      const float sg1 = __half2float(__ushort_as_half(__ldg(s1_row + g)));
      const float og1 = __half2float(__ushort_as_half(__ldg(o1_row + g)));
      uint4 w2 = make_uint4(0U, 0U, 0U, 0U);
      float sg2 = 0.0f;
      float og2 = 0.0f;
      if constexpr (kGlu) {
        w2 = LoadFracQ4U4(w2_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U),
                          w2_align16);
        sg2 = __half2float(__ushort_as_half(__ldg(s2_row + g)));
        og2 = __half2float(__ushort_as_half(__ldg(o2_row + g)));
      }
#pragma unroll
      for (int r = 0; r < kMaxRows; ++r) {
        if (static_cast<std::uint32_t>(r) < a.rows) {
          const auto* const xp = reinterpret_cast<const float4*>(&sm_x[r][sub_lane][0]);
          const float4 x0 = xp[0];
          const float4 x1 = xp[1];
          const float4 x2 = xp[2];
          const float4 x3 = xp[3];
          const float4 x4 = xp[4];
          const float4 x5 = xp[5];
          const float4 x6 = xp[6];
          const float4 x7 = xp[7];
          float xs = __fadd_rn(__fadd_rn(FracQ4SumF32_8(x0, x1), FracQ4SumF32_8(x2, x3)),
                               __fadd_rn(FracQ4SumF32_8(x4, x5), FracQ4SumF32_8(x6, x7)));
          float d1 = 0.0f;
          FracQ4DotF32Word(w1.x, x0, x1, d1);
          FracQ4DotF32Word(w1.y, x2, x3, d1);
          FracQ4DotF32Word(w1.z, x4, x5, d1);
          FracQ4DotF32Word(w1.w, x6, x7, d1);
          d1 = __fadd_rn(d1, __shfl_down_sync(sub_mask, d1, 4, 8));
          d1 = __fadd_rn(d1, __shfl_down_sync(sub_mask, d1, 2, 8));
          d1 = __fadd_rn(d1, __shfl_down_sync(sub_mask, d1, 1, 8));
          xs = __fadd_rn(xs, __shfl_down_sync(sub_mask, xs, 4, 8));
          xs = __fadd_rn(xs, __shfl_down_sync(sub_mask, xs, 2, 8));
          xs = __fadd_rn(xs, __shfl_down_sync(sub_mask, xs, 1, 8));
          if (sub_lane == 0U) {
            acc1[r] = __fmaf_rn(sg1, __fmaf_rn(og1, xs, d1), acc1[r]);
          }
          if constexpr (kGlu) {
            float d2 = 0.0f;
            FracQ4DotF32Word(w2.x, x0, x1, d2);
            FracQ4DotF32Word(w2.y, x2, x3, d2);
            FracQ4DotF32Word(w2.z, x4, x5, d2);
            FracQ4DotF32Word(w2.w, x6, x7, d2);
            d2 = __fadd_rn(d2, __shfl_down_sync(sub_mask, d2, 4, 8));
            d2 = __fadd_rn(d2, __shfl_down_sync(sub_mask, d2, 2, 8));
            d2 = __fadd_rn(d2, __shfl_down_sync(sub_mask, d2, 1, 8));
            if (sub_lane == 0U) {
              acc2[r] = __fmaf_rn(sg2, __fmaf_rn(og2, xs, d2), acc2[r]);
            }
          }
        }
      }
    }
    if (g + 1U < num_groups) __syncthreads();
  }

  if (row_active && sub_lane == 0U) {
    const float rs1 = RowScale(a.w, r_w1);
    const float rs2 = kGlu ? RowScale(a.w2, r_w2) : 1.0f;
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      if (static_cast<std::uint32_t>(r) < a.rows) {
        float v = acc1[r] * rs1;
        if constexpr (kGlu) {
          v = Glu(a.glu, v, acc2[r] * rs2, a.limit, a.up_limit);
        } else {
          if (a.c != nullptr) {
            v += a.c[(static_cast<std::uint64_t>(r) * a.c_stride) + out_row];
          }
          if (a.relu2) {
            const float p = fmaxf(v, 0.0f);
            v = p * p;
          }
        }
        a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + out_row] = v;
      }
    }
  }
}

template <int kMaxRows>
__global__ void __launch_bounds__(128) FracQ4G256W4A16F32VecMultiKernel(const MultiArgs ma) {
  constexpr int kSubWarps = 16;
  constexpr int kThreads = 128;
  __shared__ __align__(16) float sm_x[kMaxRows][8][36];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t num_groups = ma.w[0].k >> 8U;

  const std::uint32_t v_out = (blockIdx.x * static_cast<std::uint32_t>(kSubWarps)) + sub_id;
  std::uint32_t proj = ma.num_projs;
  std::uint32_t local_out = 0U;
  std::uint32_t base_out = 0U;
#pragma unroll
  for (std::uint32_t p = 0U; p < kMaxMultiProjs; ++p) {
    if (p < ma.num_projs) {
      const std::uint32_t n = ma.outputs[p];
      if (v_out >= base_out && v_out < base_out + n) {
        proj = p;
        local_out = v_out - base_out;
      }
      base_out += n;
    }
  }
  const bool row_active = proj < ma.num_projs;
  const Operand w = row_active ? ma.w[proj] : ma.w[0];
  const std::uint32_t r_w = row_active ? (ma.first[proj] + local_out) : 0U;
  const std::uint8_t* const w_row = w.data + (static_cast<std::uint64_t>(r_w) * w.row_bytes);
  const auto* const s_row = reinterpret_cast<const unsigned short*>(
      w.scales + (static_cast<std::uint64_t>(r_w) * w.scale_row_bytes));
  const auto* const o_row = reinterpret_cast<const unsigned short*>(
      w.biases + (static_cast<std::uint64_t>(r_w) * w.scale_row_bytes));
  const bool w_align16 = ((reinterpret_cast<std::uintptr_t>(w.data) | w.row_bytes) & 15U) == 0U;

  float acc[kMaxRows];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;

  const std::uint32_t sub_mask = 0xFFU << (tid & 24U);
  for (std::uint32_t g = 0U; g < num_groups; ++g) {
    for (std::uint32_t r = 0U; r < ma.rows; ++r) {
      const float* const xr = ma.x + (static_cast<std::uint64_t>(r) * ma.x_stride) + (g << 8U);
      const bool x_align16 = (reinterpret_cast<std::uintptr_t>(xr) & 15U) == 0U;
      for (std::uint32_t i = tid; i < 64U; i += static_cast<std::uint32_t>(kThreads)) {
        const std::uint32_t seg = i >> 3U;
        const std::uint32_t off = (i & 7U) << 2U;
        float4 v;
        if (x_align16) {
          v = __ldg(reinterpret_cast<const float4*>(xr) + i);
        } else {
          const std::uint32_t base = i << 2U;
          v = make_float4(__ldg(xr + base), __ldg(xr + base + 1U), __ldg(xr + base + 2U),
                          __ldg(xr + base + 3U));
        }
        *reinterpret_cast<float4*>(&sm_x[r][seg][off]) = v;
      }
    }
    __syncthreads();

    if (row_active) {
      const uint4 wv =
          LoadFracQ4U4(w_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U), w_align16);
      const float sg = __half2float(__ushort_as_half(__ldg(s_row + g)));
      const float og = __half2float(__ushort_as_half(__ldg(o_row + g)));
#pragma unroll
      for (int r = 0; r < kMaxRows; ++r) {
        if (static_cast<std::uint32_t>(r) < ma.rows) {
          const auto* const xp = reinterpret_cast<const float4*>(&sm_x[r][sub_lane][0]);
          const float4 x0 = xp[0];
          const float4 x1 = xp[1];
          const float4 x2 = xp[2];
          const float4 x3 = xp[3];
          const float4 x4 = xp[4];
          const float4 x5 = xp[5];
          const float4 x6 = xp[6];
          const float4 x7 = xp[7];
          float xs = __fadd_rn(__fadd_rn(FracQ4SumF32_8(x0, x1), FracQ4SumF32_8(x2, x3)),
                               __fadd_rn(FracQ4SumF32_8(x4, x5), FracQ4SumF32_8(x6, x7)));
          float d = 0.0f;
          FracQ4DotF32Word(wv.x, x0, x1, d);
          FracQ4DotF32Word(wv.y, x2, x3, d);
          FracQ4DotF32Word(wv.z, x4, x5, d);
          FracQ4DotF32Word(wv.w, x6, x7, d);
          d = __fadd_rn(d, __shfl_down_sync(sub_mask, d, 4, 8));
          d = __fadd_rn(d, __shfl_down_sync(sub_mask, d, 2, 8));
          d = __fadd_rn(d, __shfl_down_sync(sub_mask, d, 1, 8));
          xs = __fadd_rn(xs, __shfl_down_sync(sub_mask, xs, 4, 8));
          xs = __fadd_rn(xs, __shfl_down_sync(sub_mask, xs, 2, 8));
          xs = __fadd_rn(xs, __shfl_down_sync(sub_mask, xs, 1, 8));
          if (sub_lane == 0U) {
            acc[r] = __fmaf_rn(sg, __fmaf_rn(og, xs, d), acc[r]);
          }
        }
      }
    }
    if (g + 1U < num_groups) __syncthreads();
  }

  if (row_active && sub_lane == 0U) {
    const float rs = RowScale(w, r_w);
    float* const y_dst = ma.y[proj];
    const std::uint64_t y_str = ma.y_stride[proj];
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      if (static_cast<std::uint32_t>(r) < ma.rows) {
        y_dst[(static_cast<std::uint64_t>(r) * y_str) + local_out] = acc[r] * rs;
      }
    }
  }
}

template <bool kGlu>
Status LaunchFracQ4G256W4A16F32Impl(const Args& a, Stream stream) {
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool small_n = a.outputs <= 1024U;
  const auto launch_vec = [&]<int kMaxR>() -> Status {
    if (small_n) {
      FracQ4G256W4A16F32VecKernel<kMaxR, kGlu, 4><<<Blocks(a.outputs, 4U), 32U, 0U, s>>>(a);
    } else {
      FracQ4G256W4A16F32VecKernel<kMaxR, kGlu, 16><<<Blocks(a.outputs, 16U), 128U, 0U, s>>>(a);
    }
    return Launched(kGlu ? "llmp.decode.frac_q4_w4a16_vec_glu" : "llmp.decode.frac_q4_w4a16_vec");
  };
  if (a.rows == 1U) return launch_vec.template operator()<1>();
  if (a.rows == 2U) return launch_vec.template operator()<2>();
  if (a.rows <= 4U) return launch_vec.template operator()<4>();
  if (a.rows <= 8U) return launch_vec.template operator()<8>();
  return launch_vec.template operator()<16>();
}

bool TryLaunchFracQ4G256W4A16F32Multi(const MultiArgs& a, Stream stream) {
  if (a.num_projs < 2U || a.num_projs > kMaxMultiProjs || a.permuted || a.rows == 0U ||
      a.rows > kMaxVectorRows || a.x == nullptr) {
    return false;
  }
  const std::uint32_t k = a.w[0].k;
  std::uint32_t total_outputs = 0U;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!FracQ4G256W4A16F32Fits(a.w[i]) || a.w[i].k != k || a.outputs[i] == 0U ||
        a.y[i] == nullptr) {
      return false;
    }
    total_outputs += a.outputs[i];
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint32_t grid = Blocks(total_outputs, 16U);
  if (a.rows == 1U) {
    FracQ4G256W4A16F32VecMultiKernel<1><<<grid, 128U, 0U, s>>>(a);
  } else if (a.rows == 2U) {
    FracQ4G256W4A16F32VecMultiKernel<2><<<grid, 128U, 0U, s>>>(a);
  } else if (a.rows <= 4U) {
    FracQ4G256W4A16F32VecMultiKernel<4><<<grid, 128U, 0U, s>>>(a);
  } else if (a.rows <= 8U) {
    FracQ4G256W4A16F32VecMultiKernel<8><<<grid, 128U, 0U, s>>>(a);
  } else {
    FracQ4G256W4A16F32VecMultiKernel<16><<<grid, 128U, 0U, s>>>(a);
  }
  return true;
}

// Single-launch in-CTA SMEM W4A8 GEMV (32 8-lane sub-warps = 32 output rows per
// 256-thread CTA) for wide single-row standalone projections up to 64M weights
// (e.g. Muse 1.5 q_proj, o_proj), avoiding a separate QuantizeFracQ4G256A8Kernel
// launch while streaming 128-byte uint4 weight groups and matching
// FracQ4AccumGroup bit-for-bit.
__global__ void __launch_bounds__(256) FracQ4G256W4A8GemvKernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  extern __shared__ __align__(16) std::uint8_t frac_smem[];
  const std::uint32_t k = a.w.k;
  const std::uint32_t num_groups = k >> 8U;
  const std::uint32_t k_i32 = k >> 2U;
  auto* const x_packed = reinterpret_cast<std::int32_t*>(frac_smem);
  auto* const sum_x_q = reinterpret_cast<std::int32_t*>(x_packed + k_i32);
  __shared__ float s_reduce[8];
  __shared__ std::uint32_t s_bad[8];
  __shared__ float s_x_scale;
  __shared__ std::uint32_t s_row_bad;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5U;
  const bool x_align16 = (reinterpret_cast<std::uintptr_t>(a.x) & 15U) == 0U;

  float local_max = 0.0f;
  bool local_bad = false;
  if (x_align16) {
    const auto* const x4 = reinterpret_cast<const float4*>(a.x);
    for (std::uint32_t i = tid; i < k_i32; i += 256U) {
      const float4 v = __ldg(x4 + i);
      local_bad = local_bad || !(v.x == v.x && v.y == v.y && v.z == v.z && v.w == v.w) ||
                  isinf(v.x) || isinf(v.y) || isinf(v.z) || isinf(v.w);
      local_max =
          fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  } else {
    for (std::uint32_t i = tid; i < k; i += 256U) {
      const float v = __ldg(a.x + i);
      local_bad = local_bad || !(v == v) || isinf(v);
      local_max = fmaxf(local_max, fabsf(v));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, off));
  }
  const std::uint32_t wbad = __ballot_sync(0xFFFFFFFFU, local_bad);
  if (lane == 0U) {
    s_reduce[warp] = local_max;
    s_bad[warp] = wbad;
  }
  __syncthreads();
  if (warp == 0U) {
    float v = (lane < 8U) ? s_reduce[lane] : 0.0f;
    std::uint32_t b = (lane < 8U) ? s_bad[lane] : 0U;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, off));
      b |= __shfl_xor_sync(0xFFFFFFFFU, b, off);
    }
    if (lane == 0U) {
      if (b != 0U) {
        s_x_scale = __uint_as_float((0x7FU << 24U) | (0xC0U << 16U));
        s_row_bad = 1U;
      } else {
        const float raw_s = fmaxf(v / 127.0f, ldexpf(1.0f, -24));
        s_x_scale = __half2float(__float2half_rn(raw_s));
        s_row_bad = 0U;
      }
    }
  }
  __syncthreads();
  const float sx = s_x_scale;
  const bool row_bad = s_row_bad != 0U;

  for (std::uint32_t g = warp; g < num_groups; g += 8U) {
    std::int32_t gsum = 0;
    const std::uint32_t xi = (g << 8U) + (lane << 3U);
    std::uint32_t even_u = 0U;
    std::uint32_t odd_u = 0U;
    if (!row_bad) {
      float vals[8];
      if (x_align16) {
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(a.x + xi));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(a.x + xi + 4U));
        vals[0] = v0.x;
        vals[1] = v0.y;
        vals[2] = v0.z;
        vals[3] = v0.w;
        vals[4] = v1.x;
        vals[5] = v1.y;
        vals[6] = v1.z;
        vals[7] = v1.w;
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) vals[j] = __ldg(a.x + xi + static_cast<std::uint32_t>(j));
      }
      int q[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float qf = sx > 0.0f ? rintf(vals[j] / sx) : 0.0f;
        const int qi = max(-127, min(127, static_cast<int>(qf)));
        q[j] = qi;
        gsum += qi;
      }
      even_u = (static_cast<std::uint32_t>(q[0] & 0xFF)) |
               (static_cast<std::uint32_t>(q[2] & 0xFF) << 8U) |
               (static_cast<std::uint32_t>(q[4] & 0xFF) << 16U) |
               (static_cast<std::uint32_t>(q[6] & 0xFF) << 24U);
      odd_u = (static_cast<std::uint32_t>(q[1] & 0xFF)) |
              (static_cast<std::uint32_t>(q[3] & 0xFF) << 8U) |
              (static_cast<std::uint32_t>(q[5] & 0xFF) << 16U) |
              (static_cast<std::uint32_t>(q[7] & 0xFF) << 24U);
    }
    *reinterpret_cast<int2*>(x_packed + (g << 6U) + (lane << 1U)) =
        make_int2(static_cast<int>(even_u), static_cast<int>(odd_u));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, off);
    }
    if (lane == 0U) sum_x_q[g] = gsum;
  }
  __syncthreads();

  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t sub_mask = 0xFFU << (tid & 24U);
  const std::uint32_t row_out = (blockIdx.x * 32U) + sub_id;
  if (row_out >= a.outputs) return;
  const std::uint32_t r = a.first + row_out;
  const std::uint8_t* const w_row = a.w.data + (static_cast<std::uint64_t>(r) * a.w.row_bytes);
  const auto* const s_row = reinterpret_cast<const unsigned short*>(
      a.w.scales + (static_cast<std::uint64_t>(r) * a.w.scale_row_bytes));
  const auto* const o_row = reinterpret_cast<const unsigned short*>(
      a.w.biases + (static_cast<std::uint64_t>(r) * a.w.scale_row_bytes));
  const bool w_align16 = ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.row_bytes) & 15U) == 0U;
  float acc = 0.0f;
  for (std::uint32_t g = 0U; g < num_groups; ++g) {
    const uint4 wv =
        LoadFracQ4U4(w_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U), w_align16);
    const auto* const xpr =
        reinterpret_cast<const std::uint32_t*>(x_packed) + (g << 6U) + (sub_lane << 3U);
    const uint4 xp0 = *reinterpret_cast<const uint4*>(xpr);
    const uint4 xp1 = *reinterpret_cast<const uint4*>(xpr + 4U);
    std::int32_t dot = FracQ4Dp4a32(wv, xp0, xp1);
    dot += __shfl_down_sync(sub_mask, dot, 4, 8);
    dot += __shfl_down_sync(sub_mask, dot, 2, 8);
    dot += __shfl_down_sync(sub_mask, dot, 1, 8);
    if (sub_lane == 0U) {
      const float sg = __half2float(__ushort_as_half(__ldg(s_row + g)));
      const float og = __half2float(__ushort_as_half(__ldg(o_row + g)));
      acc = FracQ4AccumGroup(acc, sg, og, sx, dot, sum_x_q[g]);
    }
  }
  if (sub_lane == 0U) {
    float v = acc * RowScale(a.w, r);
    if (a.c != nullptr) v += a.c[row_out];
    if (a.relu2) {
      const float p = fmaxf(v, 0.0f);
      v = p * p;
    }
    a.y[row_out] = v;
  }
#else
  (void)a;
#endif
}

// 16-way K-split W4A8 kernel (256 threads = 2 output rows * 16 8-lane K-subwarps
// per CTA) for narrow standalone projections (outputs <= 512, k <= 16384,
// rows = 1..16, e.g. Muse 1.5 kv_proj N=256 during decode and DFlash-2 verify).
// Each group term is staged as (sg * sx, og * sum_xq + dot) and reduced in
// g = 0 .. num_groups - 1 order with __fmaf_rn so output is 0.0F bit-exact with
// FracQ4G256W4A8VecKernel, FracQ4G256W4A8GemvKernel, and FracQ4G256W4A8MmaKernel.
template <int kMaxRows>
__global__ void __launch_bounds__(256)
    FracQ4G256W4A8SplitKKernel(const Args a, const std::int32_t* __restrict__ x_packed,
                               const std::int32_t* __restrict__ sum_xq,
                               const float* __restrict__ sx_in) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  __shared__ float2 sm_terms[2][kMaxRows][64];
  __shared__ float sm_sx[kMaxRows];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t k_sub = (tid >> 3U) & 15U;
  const std::uint32_t out_slot = tid >> 7U;
  const std::uint32_t sub_mask = 0xFFU << (tid & 24U);
  const std::uint32_t k = a.w.k;
  const std::uint32_t num_groups = k >> 8U;
  const std::uint32_t k_i32 = k >> 2U;

  if (tid < a.rows) {
    sm_sx[tid] = __ldg(sx_in + tid);
  }
  __syncthreads();

  const std::uint32_t out_row = (blockIdx.x * 2U) + out_slot;
  if (out_row < a.outputs) {
    const std::uint32_t r_w = a.first + out_row;
    const std::uint8_t* const w_row = a.w.data + (static_cast<std::uint64_t>(r_w) * a.w.row_bytes);
    const auto* const s_row = reinterpret_cast<const unsigned short*>(
        a.w.scales + (static_cast<std::uint64_t>(r_w) * a.w.scale_row_bytes));
    const auto* const o_row = reinterpret_cast<const unsigned short*>(
        a.w.biases + (static_cast<std::uint64_t>(r_w) * a.w.scale_row_bytes));
    const bool w_align16 =
        ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.row_bytes) & 15U) == 0U;

    for (std::uint32_t g = k_sub; g < num_groups; g += 16U) {
      const uint4 wv =
          LoadFracQ4U4(w_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U), w_align16);
      const float sg = __half2float(__ushort_as_half(__ldg(s_row + g)));
      const float og = __half2float(__ushort_as_half(__ldg(o_row + g)));
#pragma unroll
      for (int r = 0; r < kMaxRows; ++r) {
        if (static_cast<std::uint32_t>(r) < a.rows) {
          const auto* const xpr = reinterpret_cast<const std::uint32_t*>(
              x_packed + (static_cast<std::uint64_t>(r) * k_i32) + (g << 6U) + (sub_lane << 3U));
          const uint4 xp0 = __ldg(reinterpret_cast<const uint4*>(xpr));
          const uint4 xp1 = __ldg(reinterpret_cast<const uint4*>(xpr + 4U));
          std::int32_t d = FracQ4Dp4a32(wv, xp0, xp1);
          d += __shfl_down_sync(sub_mask, d, 4, 8);
          d += __shfl_down_sync(sub_mask, d, 2, 8);
          d += __shfl_down_sync(sub_mask, d, 1, 8);
          if (sub_lane == 0U) {
            const std::int32_t sum_r =
                __ldg(sum_xq + (static_cast<std::uint64_t>(r) * num_groups) + g);
            const float scale = __fmul_rn(sg, sm_sx[r]);
            const float term = __fmaf_rn(og, __int2float_rn(sum_r), __int2float_rn(d));
            sm_terms[out_slot][r][g] = make_float2(scale, term);
          }
        }
      }
    }
  }
  __syncthreads();

  if (tid < (2U * a.rows)) {
    const std::uint32_t red_slot = tid / a.rows;
    const std::uint32_t red_r = tid % a.rows;
    const std::uint32_t red_out = (blockIdx.x * 2U) + red_slot;
    if (red_out < a.outputs) {
      float acc = 0.0f;
      for (std::uint32_t g = 0U; g < num_groups; ++g) {
        const float2 t = sm_terms[red_slot][red_r][g];
        acc = __fmaf_rn(t.x, t.y, acc);
      }
      float v = acc * RowScale(a.w, a.first + red_out);
      if (a.c != nullptr) {
        v += a.c[(static_cast<std::uint64_t>(red_r) * a.c_stride) + red_out];
      }
      if (a.relu2) {
        const float p = fmaxf(v, 0.0f);
        v = p * p;
      }
      a.y[(static_cast<std::uint64_t>(red_r) * a.y_stride) + red_out] = v;
    }
  }
#else
  (void)a;
  (void)x_packed;
  (void)sum_xq;
  (void)sx_in;
#endif
}

template <bool kGlu>
Status LaunchFracQ4G256W4A8Impl(const Args& a, Stream stream) {
  if (!FracQ4G256W4A8Fits(a.w) || a.rows == 0U || a.outputs == 0U || a.x == nullptr ||
      a.y == nullptr || a.x_bf16 != nullptr || a.y_bf16 != nullptr || a.order != nullptr ||
      !AffineDeviceHas(execution::kDp4a)) {
    return std::unexpected("frac_q4_w4a8: unsupported operand or device");
  }
  if constexpr (kGlu) {
    if (!FracQ4G256W4A8Fits(a.w2) || a.w2.k != a.w.k || (a.x2 != nullptr && a.x2 != a.x) ||
        a.order2 != nullptr) {
      return std::unexpected("frac_q4_w4a8_glu: mismatched gate/up operands");
    }
  }

  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint64_t need = FracQ4W4A8ScratchBytes(a.w.k, a.rows);
  const bool has_scratch = a.prepared != nullptr && a.prepared_bytes >= need &&
                           (reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) == 0U;
  if constexpr (!kGlu) {
    if (a.rows == 1U && (a.outputs > 512U || !has_scratch) && a.w.k <= 32768U &&
        (static_cast<std::uint64_t>(a.outputs) * a.w.k <= (64ULL << 20U))) {
      const std::size_t smem_bytes =
          static_cast<std::size_t>(a.w.k) + ((static_cast<std::size_t>(a.w.k) >> 8U) * 4U);
      FracQ4G256W4A8GemvKernel<<<Blocks(a.outputs, 32U), 256U, smem_bytes, s>>>(a);
      return Launched("llmp.decode.frac_q4_w4a8_gemv");
    }
  }
  const bool use_mma = has_scratch && AffineDeviceHas(execution::kBf16Mma | execution::kInt8Mma) &&
                       a.rows > kMaxVectorRows;
  const bool small_n = a.outputs <= 1024U;
  const bool prequant = has_scratch;

  std::int32_t* x_packed = nullptr;
  std::int32_t* sum_xq = nullptr;
  float* sx = nullptr;
  if (prequant) {
    auto* const base = static_cast<std::uint8_t*>(a.prepared);
    const std::uint64_t xp_bytes = AffinePreparedAlign(static_cast<std::uint64_t>(a.rows) * a.w.k);
    const std::uint64_t sum_bytes =
        AffinePreparedAlign(static_cast<std::uint64_t>(a.rows) * (a.w.k / 256U) * 4U);
    x_packed = reinterpret_cast<std::int32_t*>(base);
    sum_xq = reinterpret_cast<std::int32_t*>(base + xp_bytes);
    sx = reinterpret_cast<float*>(base + xp_bytes + sum_bytes);
    const std::uint32_t q_grid = std::min<std::uint32_t>(a.rows, 65535U);
    QuantizeFracQ4G256A8Kernel<<<q_grid, 256U, 0U, s>>>(a.x, a.x_stride, a.rows, a.w.k, x_packed,
                                                        sum_xq, sx);
  }

  if (use_mma) {
    const auto* const xp_u8 = reinterpret_cast<const std::uint8_t*>(x_packed);
    const AffineDevice dev = AffineDeviceOf();
    const auto launch_mma = [&]<int kBM, int kStages>() -> Status {
      constexpr std::uint32_t kSmem = FracQ4MmaSharedBytes<kBM, kStages>();
      constexpr std::uint32_t kThreads = 256U;
      constexpr std::uint32_t kTileOut = kGlu ? (kFq4MmaBN / 2U) : kFq4MmaBN;
      const dim3 grid(Blocks(a.outputs, kTileOut), Blocks(a.rows, kBM));
      const std::uint32_t l2_group = AffineDensePipeL2Group(grid.y, kBM, a.w.k, dev);
      FracQ4G256W4A8MmaKernel<kBM, kStages, kGlu>
          <<<grid, kThreads, kSmem, s>>>(a, xp_u8, sum_xq, sx, l2_group);
      return Launched(kGlu ? "llmp.decode.frac_q4_w4a8_mma_glu" : "llmp.decode.frac_q4_w4a8_mma");
    };
    if (a.rows <= 48U) return launch_mma.template operator()<32, 3>();
    if (a.rows <= 256U) return launch_mma.template operator()<64, 3>();
    return launch_mma.template operator()<128, 3>();
  }

  if (a.rows > 16U) {
    // Fallback without scratch or SM80+ MMA: chunk in 16-row slices through VecKernel.
    for (std::uint32_t r0 = 0U; r0 < a.rows; r0 += 16U) {
      Args slice = a;
      slice.rows = std::min<std::uint32_t>(16U, a.rows - r0);
      slice.x = a.x + (static_cast<std::uint64_t>(r0) * a.x_stride);
      slice.y = a.y + (static_cast<std::uint64_t>(r0) * a.y_stride);
      if (a.c != nullptr) slice.c = a.c + (static_cast<std::uint64_t>(r0) * a.c_stride);
      const std::int32_t* const sl_xp =
          prequant ? (x_packed + (static_cast<std::uint64_t>(r0) * (a.w.k / 4U))) : nullptr;
      const std::int32_t* const sl_sum =
          prequant ? (sum_xq + (static_cast<std::uint64_t>(r0) * (a.w.k / 256U))) : nullptr;
      const float* const sl_sx = prequant ? (sx + r0) : nullptr;
      FracQ4G256W4A8VecKernel<16, kGlu, 16>
          <<<Blocks(slice.outputs, 16U), 128U, 0U, s>>>(slice, sl_xp, sl_sum, sl_sx);
    }
    return Launched(kGlu ? "llmp.decode.frac_q4_w4a8_vec_glu" : "llmp.decode.frac_q4_w4a8_vec");
  }

  if constexpr (!kGlu) {
    if (prequant && a.outputs <= 512U && a.w.k <= 16384U) {
      const std::uint32_t grid = Blocks(a.outputs, 2U);
      if (a.rows == 1U) {
        FracQ4G256W4A8SplitKKernel<1><<<grid, 256U, 0U, s>>>(a, x_packed, sum_xq, sx);
      } else if (a.rows == 2U) {
        FracQ4G256W4A8SplitKKernel<2><<<grid, 256U, 0U, s>>>(a, x_packed, sum_xq, sx);
      } else if (a.rows <= 4U) {
        FracQ4G256W4A8SplitKKernel<4><<<grid, 256U, 0U, s>>>(a, x_packed, sum_xq, sx);
      } else if (a.rows <= 8U) {
        FracQ4G256W4A8SplitKKernel<8><<<grid, 256U, 0U, s>>>(a, x_packed, sum_xq, sx);
      } else {
        FracQ4G256W4A8SplitKKernel<16><<<grid, 256U, 0U, s>>>(a, x_packed, sum_xq, sx);
      }
      return Launched("llmp.decode.frac_q4_w4a8_splitk");
    }
  }

  const auto launch_vec = [&]<int kMaxR>() -> Status {
    if (small_n) {
      FracQ4G256W4A8VecKernel<kMaxR, kGlu, 4>
          <<<Blocks(a.outputs, 4U), 32U, 0U, s>>>(a, x_packed, sum_xq, sx);
    } else {
      FracQ4G256W4A8VecKernel<kMaxR, kGlu, 16>
          <<<Blocks(a.outputs, 16U), 128U, 0U, s>>>(a, x_packed, sum_xq, sx);
    }
    return Launched(kGlu ? "llmp.decode.frac_q4_w4a8_vec_glu" : "llmp.decode.frac_q4_w4a8_vec");
  };
  if (a.rows == 1U) return launch_vec.template operator()<1>();
  if (a.rows == 2U) return launch_vec.template operator()<2>();
  if (a.rows <= 4U) return launch_vec.template operator()<4>();
  if (a.rows <= 8U) return launch_vec.template operator()<8>();
  return launch_vec.template operator()<16>();
}

bool TryLaunchFracQ4G256W4A8Multi(const MultiArgs& a, Stream stream) {
  if (a.num_projs < 2U || a.num_projs > kMaxMultiProjs || a.permuted || a.rows == 0U ||
      a.rows > kMaxVectorRows || a.x == nullptr || !AffineDeviceHas(execution::kDp4a)) {
    return false;
  }
  const std::uint32_t k = a.w[0].k;
  const std::uint64_t need = FracQ4W4A8ScratchBytes(k, a.rows);
  if (a.prepared == nullptr || a.prepared_bytes < need ||
      (reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) != 0U) {
    return false;
  }
  std::uint32_t total_outputs = 0U;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!FracQ4G256W4A8Fits(a.w[i]) || a.w[i].k != k || a.outputs[i] == 0U || a.y[i] == nullptr) {
      return false;
    }
    total_outputs += a.outputs[i];
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  auto* const base = static_cast<std::uint8_t*>(a.prepared);
  const std::uint64_t xp_bytes = AffinePreparedAlign(static_cast<std::uint64_t>(a.rows) * k);
  const std::uint64_t sum_bytes =
      AffinePreparedAlign(static_cast<std::uint64_t>(a.rows) * (k / 256U) * 4U);
  auto* const x_packed = reinterpret_cast<std::int32_t*>(base);
  auto* const sum_xq = reinterpret_cast<std::int32_t*>(base + xp_bytes);
  auto* const sx = reinterpret_cast<float*>(base + xp_bytes + sum_bytes);
  QuantizeFracQ4G256A8Kernel<<<a.rows, 256U, 0U, s>>>(a.x, a.x_stride, a.rows, k, x_packed, sum_xq,
                                                      sx);

  const std::uint32_t grid = Blocks(total_outputs, 16U);
  if (a.rows == 1U) {
    FracQ4G256W4A8VecMultiKernel<1><<<grid, 128U, 0U, s>>>(a, x_packed, sum_xq, sx);
  } else if (a.rows == 2U) {
    FracQ4G256W4A8VecMultiKernel<2><<<grid, 128U, 0U, s>>>(a, x_packed, sum_xq, sx);
  } else if (a.rows <= 4U) {
    FracQ4G256W4A8VecMultiKernel<4><<<grid, 128U, 0U, s>>>(a, x_packed, sum_xq, sx);
  } else if (a.rows <= 8U) {
    FracQ4G256W4A8VecMultiKernel<8><<<grid, 128U, 0U, s>>>(a, x_packed, sum_xq, sx);
  } else {
    FracQ4G256W4A8VecMultiKernel<16><<<grid, 128U, 0U, s>>>(a, x_packed, sum_xq, sx);
  }
  return true;
}

template <bool kGlu>
Status LaunchAffineVector(const Args& a, Stream stream) {
  if ((a.w.scale_type & kAffineFractionalOffset) != 0U ||
      (kGlu && (a.w2.scale_type & kAffineFractionalOffset) != 0U)) {
    if (a.x_bf16 != nullptr || a.y_bf16 != nullptr) {
      return std::unexpected("affine vector: fractional offset does not support BF16 I/O");
    }
    const bool auto_vec =
        a.vector_path == VectorPath::kAuto || a.vector_path == VectorPath::kAutoRows;
    const bool common_io = a.rows >= 1U && a.outputs != 0U && a.x != nullptr && a.y != nullptr &&
                           a.x_bf16 == nullptr && a.y_bf16 == nullptr && a.order == nullptr;
    const bool w4a8_ok = auto_vec && common_io && FracQ4G256W4A8Fits(a.w) &&
                         (!kGlu || (FracQ4G256W4A8Fits(a.w2) && a.w2.k == a.w.k &&
                                    (a.x2 == nullptr || a.x2 == a.x) && a.order2 == nullptr)) &&
                         AffineDeviceHas(execution::kDp4a);
    if (w4a8_ok) {
      return LaunchFracQ4G256W4A8Impl<kGlu>(a, stream);
    }
    const bool w4a16_f32_ok = auto_vec && common_io && a.rows <= kMaxVectorRows &&
                              FracQ4G256W4A16F32Fits(a.w) &&
                              (!kGlu || (FracQ4G256W4A16F32Fits(a.w2) && a.w2.k == a.w.k &&
                                         (a.x2 == nullptr || a.x2 == a.x) && a.order2 == nullptr));
    if (w4a16_f32_ok) {
      return LaunchFracQ4G256W4A16F32Impl<kGlu>(a, stream);
    }
    Args fb = a;
    if (auto ok = MaterializePermutedInput<kGlu>(fb, stream); !ok) return ok;
    return LaunchAffineFallback<kGlu>(fb, stream, !(kGlu && a.order != nullptr));
  }
  if constexpr (!kGlu) {
    if (a.x_bf16 != nullptr || a.y_bf16 != nullptr) {
      if (a.x_bf16 == nullptr || !AffineDensePipeFits(a.w) ||
          (a.w.scale_type & kAffineScaleElement) != 2U || a.rows < 1U || a.rows > 4U ||
          (a.w.group != 32U && a.w.group != 64U) ||
          ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) != 0U) ||
          ((a.w.row_bytes & 15U) != 0U) ||
          ((reinterpret_cast<std::uintptr_t>(a.x_bf16) & 15U) != 0U) || ((a.x_stride & 7U) != 0U)) {
        return std::unexpected(
            "vector: BF16 I/O requires 16B-aligned 4-bit bias-mode BF16 affine (g=32/64, rows "
            "1..4)");
      }
      auto* const s = static_cast<cudaStream_t>(stream);
      const bool grp32 = (a.w.group == 32U);
      if (a.y_bf16 != nullptr) {
        return grp32 ? LaunchAffineBf16IoVec<true, true>(a, s)
                     : LaunchAffineBf16IoVec<false, true>(a, s);
      }
      return grp32 ? LaunchAffineBf16IoVec<true, false>(a, s)
                   : LaunchAffineBf16IoVec<false, false>(a, s);
    }
  }
  if (TryLaunchAffineBf16OffsetM1<kGlu>(a, stream) || TryLaunchAffineZpMmaSmallM<kGlu>(a, stream) ||
      TryLaunchAffineZpVec128<kGlu>(a, stream) || TryLaunchAffineBf16OffsetMn<kGlu>(a, stream) ||
      TryLaunchAffineQmmSmallM<kGlu>(a, stream)) {
    return Launched(kGlu ? "llmp.decode.vector_glu" : "llmp.decode.vector");
  }
  const std::uint32_t groups = AffineGroupsPerChunk(a.w);  // a chunk's
  const AffineDevice device = AffineDeviceOf();
  const auto x_aligned = [&](const float* x, const std::uint32_t* ord) {
    if (ord != nullptr) return reinterpret_cast<std::uintptr_t>(ord) % 16U == 0;
    return x == nullptr || (reinterpret_cast<std::uintptr_t>(x) % 16U == 0 && a.x_stride % 4U == 0);
  };
  // F12-MLX-SPEED: single-part BF16 tensor-core decode for 4-bit bias-mode BF16
  // MLX affine weights on ordinary decode (.rows / kAutoRows), gated by D-126
  // NumericalChange::kBf16VectorProductInput (bf16_input_truncation).
  const bool bf16_offset_ok =
      a.bf16_input_truncation &&
      (a.vector_path == VectorPath::kAutoRows || a.vector_path == VectorPath::kTiles) &&
      (a.w.scale_type & kAffineF16Tiles) == 0 && (a.w.scale_type & kAffineFractionalOffset) == 0 &&
      AffineOffset(a.w) && groups != 0 && device.mma && a.rows >= 1 && a.rows <= kMaxVectorRows &&
      a.outputs != 0 && x_aligned(a.x, a.order) &&
      (!kGlu ||
       ((a.w2.scale_type & kAffineF16Tiles) == 0 &&
        (a.w2.scale_type & kAffineFractionalOffset) == 0 && AffineGroupsPerChunk(a.w2) == groups &&
        a.w2.k == a.w.k && x_aligned(a.x2, a.order2) && AffineOffset(a.w2)));
  if (bf16_offset_ok) {
    return LaunchAffineVectorElement<__nv_bfloat16, kGlu>(a, groups, true, device.sms, stream);
  }
  if (a.vector_path == VectorPath::kAutoRows && device.mma && !kGlu && a.c == nullptr &&
      a.rows >= 2U && a.rows <= 4U && a.outputs != 0U && a.w.bits == 4U && a.w.group == 32U &&
      !AffineOffset(a.w) && a.w.k == 256U &&
      (reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U && (a.w.row_bytes & 15U) == 0U &&
      x_aligned(a.x, a.order)) {
    Args mat = a;
    if (auto ok = MaterializePermutedInput<kGlu>(mat, stream); !ok) return ok;
    auto* s = static_cast<cudaStream_t>(stream);
    if (mat.rows == 2U) {
      Affine4G32ShortKKernel<2, 2><<<Blocks(mat.outputs, 16U), 64U, 0, s>>>(mat);
    } else {
      Affine4G32ShortKKernel<4, 2><<<Blocks(mat.outputs, 16U), 64U, 0, s>>>(mat);
    }
    return Launched("llmp.decode.vector");
  }
  if (a.vector_path == VectorPath::kAutoRows && device.mma && a.c == nullptr && a.rows == 2U &&
      a.outputs != 0U && a.w.bits == 4U && a.w.group == 32U && !AffineOffset(a.w) &&
      (kGlu || a.w.k >= 8192U || a.outputs <= 256U) && a.w.k >= 1024U && (a.w.k % 32U) == 0U &&
      (reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U && (a.w.row_bytes & 15U) == 0U &&
      x_aligned(a.x, a.order) &&
      (!kGlu ||
       (a.w2.bits == 4U && a.w2.group == 32U && a.w2.k == a.w.k && !AffineOffset(a.w2) &&
        (a.w2.scale_type == a.w.scale_type) &&
        (reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U && (a.w2.row_bytes & 15U) == 0U &&
        (a.x2 == nullptr || a.x2 == a.x) && (a.order2 == nullptr || a.order2 == a.order)))) {
    Args mat = a;
    if (auto ok = MaterializePermutedInput<kGlu>(mat, stream); !ok) return ok;
    return LaunchAffine4G32DirectCols<2, kGlu>(mat, stream);
  }
  const std::uint32_t persist_max_ctas = static_cast<std::uint32_t>(std::max(device.sms, 0)) *
                                         static_cast<std::uint32_t>(kPersistBlocksPerSm);
  const std::uint32_t persist_n_tiles =
      (a.outputs + (kPersistWarps * 16U) - 1U) / (kPersistWarps * 16U);
  const std::uint32_t persist_k_steps = (a.w.k / kAffineChunk) / kPersistStageChunks;
  const std::uint64_t persist_total_iters =
      static_cast<std::uint64_t>(persist_n_tiles) * persist_k_steps;
  const bool persist_auto =
      !kGlu && groups == 1U && a.vector_path == VectorPath::kAutoRows && device.clusters &&
      a.rows <= 4U && (a.w.k % (kPersistStageChunks * kAffineChunk) == 0U) &&
      a.prepared != nullptr && AffineCodes<kGlu>(a) >= (2ULL << 20U) && persist_max_ctas >= 1U &&
      persist_max_ctas <= kAffinePersistMaxCtas && persist_n_tiles < 512U &&
      persist_total_iters > 0U &&
      persist_total_iters < static_cast<std::uint64_t>(persist_max_ctas) * 64U;
  // Single-part F16 input fast path for ordinary decode (.rows) on F16-activation
  // 4-bit zero-point affine weights (AWQ / F16 GPTQ, group >= 128) on cluster-capable
  // GPUs and as fallback for rows >= 2 on pre-cluster MMA GPUs (where M=1 takes
  // AffineZpVec128Kernel and M=2..8 g=128 takes AffineZpMma256Kernel).
  const bool f16_single_ok =
      a.vector_path == VectorPath::kAutoRows && a.vector_input == 0U && a.vector_mtile == 0U &&
      (device.clusters || a.rows >= 2U) && device.mma && groups == 1U &&
      (a.w.scale_type & kAffineF16Tiles) != 0 && !AffineOffset(a.w) && a.rows >= 1U &&
      a.rows <= kMaxVectorRows && a.outputs != 0U && x_aligned(a.x, a.order) &&
      a.prepared != nullptr && AffineCodes<kGlu>(a) >= (2ULL << 20U) &&
      (!kGlu || ((a.w2.scale_type & kAffineF16Tiles) != 0 && AffineGroupsPerChunk(a.w2) == 1U &&
                 a.w2.k == a.w.k && x_aligned(a.x2, a.order2) && !AffineOffset(a.w2)));
  if (f16_single_ok) {
    return LaunchAffineVectorAs<Half1, 1, 1, kGlu, false>(a, device.sms, stream);
  }
  // Single-part BF16 input fast path for ordinary decode (.rows) on BF16-activation
  // 4-bit zero-point affine weights (GPTQ / compressed-tensors W4A16, group >= 128).
  const bool bf16_single_ok =
      a.vector_path == VectorPath::kAutoRows && a.vector_input == 0U && a.vector_mtile == 0U &&
      device.mma && groups == 1U && (a.w.scale_type & kAffineF16Tiles) == 0 && !AffineOffset(a.w) &&
      a.rows >= 1U && a.rows <= kMaxVectorRows && a.outputs != 0U && x_aligned(a.x, a.order) &&
      a.prepared != nullptr && AffineCodes<kGlu>(a) >= (2ULL << 20U) &&
      (!kGlu || ((a.w2.scale_type & kAffineF16Tiles) == 0 && AffineGroupsPerChunk(a.w2) == 1U &&
                 a.w2.k == a.w.k && x_aligned(a.x2, a.order2) && !AffineOffset(a.w2)));
  if (bf16_single_ok) {
    return LaunchAffineVectorAs<__nv_bfloat16, 1, 1, kGlu, false>(a, device.sms, stream);
  }
  bool fast = a.vector_path != VectorPath::kF32 && groups != 0 && device.mma && a.rows >= 1 &&
              a.rows <= kMaxVectorRows && a.outputs != 0 && x_aligned(a.x, a.order) &&
              (a.vector_path == VectorPath::kTiles || persist_auto ||
               AffineTilesPay<kGlu>(a, groups, device));
  if constexpr (kGlu) {
    fast = fast && AffineGroupsPerChunk(a.w2) == groups && a.w2.k == a.w.k &&
           x_aligned(a.x2, a.order2) && AffineOffset(a.w2) == AffineOffset(a.w);
  }
  if (!fast) {
    Args fb = a;
    if (auto ok = MaterializePermutedInput<kGlu>(fb, stream); !ok) return ok;
    return LaunchAffineFallback<kGlu>(fb, stream, !(kGlu && a.order != nullptr));
  }
  // F16 tiles for every model (F11-2d): 2-part prescaled F16 (within 2^-22 of F32).
  return LaunchAffineVectorElement<__half, kGlu>(a, groups, AffineOffset(a.w), device.sms, stream);
}

// Merged persistent stream-K affine 4-bit vector kernel for 2-3 sibling
// projections sharing one input x (e.g. Q/K/V or GDN QKV/Z). Prepares x once,
// then distributes all projections' N-tiles x K-steps evenly across 2 CTAs/SM
// with zero weight concatenation and zero wave gaps between projections.
template <class T, int kP, bool kOffset>
__global__ void __launch_bounds__(kPersistWarps * 32, kPersistBlocksPerSm)
    AffinePersistentMultiKernel(const MultiArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kParts = Element2<T>::kParts;
  constexpr int kStages = kPersistStages;
  constexpr std::uint32_t kStageChunks = kPersistStageChunks;
  constexpr int kWpl = 4 / kP;
  constexpr std::uint32_t kGroupBytes = kAffineChunkBytes / kP;
  constexpr std::uint32_t kTileOut = kPersistWarps * 16U;  // 64 outputs/tile
  constexpr bool kScaled = std::is_same_v<T, __half>;
  extern __shared__ __align__(16) std::uint8_t persist_shared[];

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;
  const std::uint32_t chunks = a.w[0].k / kAffineChunk;
  const std::uint32_t k_steps = chunks / kStageChunks;

  std::uint32_t tile_off[kMaxMultiProjs + 1];
  tile_off[0] = 0U;
#pragma unroll
  for (std::uint32_t i = 0; i < kMaxMultiProjs; ++i) {
    tile_off[i + 1] =
        tile_off[i] + (i < a.num_projs ? ((a.outputs[i] + kTileOut - 1U) / kTileOut) : 0U);
  }
  const std::uint32_t total_n_tiles = tile_off[a.num_projs];
  const std::uint64_t total_iters = static_cast<std::uint64_t>(total_n_tiles) * k_steps;
  const std::uint32_t num_ctas = gridDim.x;
  const std::uint32_t b = blockIdx.x;
  const std::uint64_t iter_begin = (static_cast<std::uint64_t>(b) * total_iters) / num_ctas;
  const std::uint64_t iter_end = (static_cast<std::uint64_t>(b + 1U) * total_iters) / num_ctas;
  if (iter_begin >= iter_end) return;

  const std::uint32_t cols = a.rows * kParts;
  const std::uint32_t sub_words = kStageChunks * 16U;
  const std::uint32_t ring_parts = cols * sub_words;
  const std::uint32_t ring_sums = kOffset ? a.rows * kPersistSumSlots : 0U;

  std::uint8_t* const staged = persist_shared + (warp * kStages * kPersistStageBytes);
  uint4* const xsplit = reinterpret_cast<uint4*>(persist_shared + kPersistCodesBytes);
  float* const xsum = reinterpret_cast<float*>(xsplit + (kStages * ring_parts));
  float* const xscale = xsum + (kStages * ring_sums);
  const AffinePrepared prepared = AffinePreparedAt(a.prepared, a.w[0].k, a.rows, 1U);

  const std::uint32_t copy_row = lane >> 4U;
  const std::uint32_t copy_byte = (lane & 15U) * 16U;

#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  if constexpr (kScaled) {
    if (threadIdx.x < a.rows) xscale[threadIdx.x] = prepared.scales[threadIdx.x];
    __syncthreads();
  }

  const auto t_first = static_cast<std::uint32_t>(iter_begin / k_steps);
  const auto t_last = static_cast<std::uint32_t>((iter_end - 1U) / k_steps);
  const auto first_ks = static_cast<std::uint32_t>(iter_begin % k_steps);
  const auto last_ks = static_cast<std::uint32_t>(iter_end % k_steps);
  const bool has_non_last = (last_ks != 0U);
  const std::uint32_t whole_end = has_non_last ? t_last : (t_last + 1U);
  const bool has_last_cta = (first_ks != 0U);
  const std::uint32_t whole_begin = has_last_cta ? (t_first + 1U) : t_first;
  bool ran_any = false;

#pragma unroll 1
  for (int phase = 0; phase < 3; ++phase) {
    std::uint32_t t_beg = 0U;
    std::uint32_t t_end = 0U;
    std::uint32_t ks_begin = 0U;
    std::uint32_t ks_end = 0U;
    if (phase == 0) {
      if (!has_non_last) continue;
      t_beg = t_last;
      t_end = t_last + 1U;
      ks_begin = (t_last == t_first) ? first_ks : 0U;
      ks_end = last_ks;
    } else if (phase == 1) {
      if (has_non_last && t_last == t_first) break;
      t_beg = whole_begin;
      t_end = whole_end;
      ks_begin = 0U;
      ks_end = k_steps;
    } else {
      if (!has_last_cta || (has_non_last && t_last == t_first)) break;
      t_beg = t_first;
      t_end = t_first + 1U;
      ks_begin = first_ks;
      ks_end = k_steps;
    }
#pragma unroll 1
    for (std::uint32_t tile_n = t_beg; tile_n < t_end; ++tile_n) {
      if (ran_any) __syncthreads();
      ran_any = true;
      std::uint32_t proj = 0U;
#pragma unroll
      for (std::uint32_t i = 1U; i < kMaxMultiProjs; ++i) {
        if (i < a.num_projs && tile_n >= tile_off[i]) proj = i;
      }
      const Operand p = a.w[proj];
      const std::uint32_t first = a.first[proj];
      const std::uint32_t outputs = a.outputs[proj];
      float* const y_base = a.y[proj];
      const std::uint64_t y_stride = a.y_stride[proj];
      const std::uint32_t local_tile = tile_n - tile_off[proj];
      const std::uint32_t tile_stages = ks_end - ks_begin;
      const std::uint32_t n0 = (local_tile * kTileOut) + (warp * 16U);

      const std::uint8_t scale_elem = p.scale_type & kAffineScaleElement;
      const bool pair16 =
          (kP >= 2) && (scale_elem != 3U) && ((p.scale_type & kAffineZeroPoint) == 0U) &&
          ((reinterpret_cast<std::uintptr_t>(p.scales) & 3U) == 0U) &&
          ((p.scale_row_bytes & 3U) == 0U) &&
          (p.biases == nullptr || ((reinterpret_cast<std::uintptr_t>(p.biases) & 3U) == 0U));
      const std::uint64_t zero_row =
          ((p.scale_type & kAffineZeroPoint) != 0U) ? ((((p.k / p.group) * 4U) + 7U) / 8U) : 0U;

      std::uint32_t row[2];
      row[0] = first + min(n0 + g, outputs - 1U);
      row[1] = first + min(n0 + g + 8U, outputs - 1U);

      const std::uint8_t* copy_src[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t lr = (2U * static_cast<std::uint32_t>(i)) + copy_row;
        const std::uint32_t out = min(n0 + lr, outputs - 1U);
        copy_src[i] =
            p.data + ((first + out) * static_cast<std::uint64_t>(p.row_bytes)) + copy_byte;
      }
      const std::uint8_t* scale_row_ptr[2];
      const std::uint8_t* bias_row_ptr[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const std::uint64_t off =
            static_cast<std::uint64_t>(row[r]) * static_cast<std::uint64_t>(p.scale_row_bytes);
        scale_row_ptr[r] = p.scales + off;
        bias_row_ptr[r] = p.biases != nullptr
                              ? (p.biases + ((p.scale_type & kAffineZeroPoint) != 0U
                                                 ? static_cast<std::uint64_t>(row[r]) * zero_row
                                                 : off))
                              : nullptr;
      }
      const auto group_of = [&](std::uint32_t chunk, int s) {
        if constexpr (kP == 1) {
          return p.group == kAffineChunk ? chunk : ((chunk * kAffineChunk) / p.group);
        }
        return ((chunk * kAffineChunk) / p.group) + static_cast<std::uint32_t>(s);
      };
      const auto issue = [&](std::uint32_t st, int slot) {
        const std::uint32_t c0 = (ks_begin + st) * kStageChunks;
        if (n0 < outputs) {
          std::uint8_t* const to = staged + (static_cast<std::uint32_t>(slot) * kPersistStageBytes);
          const std::uint64_t k_off = static_cast<std::uint64_t>(c0) * kAffineChunkBytes;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const std::uint32_t lr = (2U * static_cast<std::uint32_t>(i)) + copy_row;
            CpAsync16(to + (lr * kPersistPitch) + (copy_byte ^ AffineSwizzle<kP>(lr)),
                      copy_src[i] + k_off);
          }
#if __CUDA_ARCH__ >= 900
          if ((copy_byte & 127U) == 0U && st + 1U < tile_stages) {
            const std::uint64_t k_off_next =
                static_cast<std::uint64_t>(c0 + kStageChunks) * kAffineChunkBytes;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              asm volatile("prefetch.global.L2 [%0];" : : "l"(copy_src[i] + k_off_next));
            }
          }
#endif
        }
        uint4* const xto = xsplit + (static_cast<std::uint32_t>(slot) * ring_parts);
        for (std::uint32_t i = threadIdx.x; i < ring_parts; i += kPersistWarps * 32U) {
          const std::uint32_t j = i & 63U;
          const std::uint32_t col = i >> 6U;
          const std::uint32_t cc = c0 + (j >> 4U);
          CpAsync16Ca(xto + (i - j) + (j ^ ((col & 1U) * 4U)),
                      prepared.parts + (((static_cast<std::uint64_t>(col) * chunks) + cc) * 16U) +
                          (j & 15U));
        }
        if constexpr (kOffset) {
          float* const sto = xsum + (static_cast<std::uint32_t>(slot) * ring_sums);
          for (std::uint32_t i = threadIdx.x; i < ring_sums; i += kPersistWarps * 32U) {
            const std::uint32_t j = i & 15U;
            if (j >= kStageChunks * kP) continue;
            const std::uint32_t t = i >> 4U;
            const std::uint32_t cc = c0 + (j / kP);
            CpAsync4(sto + i, prepared.sums + (t * prepared.sums_per_row) + (cc * kP) + (j % kP));
          }
        }
        CpAsyncCommit();
      };
      const bool p_has_zp = (p.scale_type & kAffineZeroPoint) != 0U;
      const bool p_has_zp_buf = p_has_zp && p.biases != nullptr;
      const bool fast_g128_group = (kP == 1) && (p.group == kAffineChunk);
      const std::uint32_t scale_stride = (scale_elem == 3U) ? 4U : 2U;
      const auto load_groups = [&](std::uint32_t st, AffineGroupBits(&gb)[2][kP]) {
        const std::uint32_t cc = ((ks_begin + st) * kStageChunks) + q;
        if (n0 < outputs) {
          if constexpr (kP == 1) {
            if (fast_g128_group) {
              const std::uint64_t s_off = static_cast<std::uint64_t>(cc) * scale_stride;
              const std::uint64_t z_off = static_cast<std::uint64_t>(cc >> 1U);
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                gb[r][0].scale = AffineScalarBits(scale_row_ptr[r] + s_off, scale_elem);
                if (p_has_zp_buf) {
                  gb[r][0].extra = __ldg(bias_row_ptr[r] + z_off);
                } else if (!p_has_zp && bias_row_ptr[r] != nullptr) {
                  gb[r][0].extra = AffineScalarBits(bias_row_ptr[r] + s_off, scale_elem);
                } else {
                  gb[r][0].extra = 0U;
                }
              }
              return;
            }
          }
          if (pair16) {
            const std::uint64_t g_off = static_cast<std::uint64_t>(group_of(cc, 0)) * 2U;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const std::uint8_t* const sp_base = scale_row_ptr[r] + g_off;
              const std::uint8_t* const bp_base =
                  bias_row_ptr[r] != nullptr ? (bias_row_ptr[r] + g_off) : nullptr;
#pragma unroll
              for (int s = 0; s < kP; s += 2) {
                const std::uint32_t sp =
                    __ldg(reinterpret_cast<const std::uint32_t*>(sp_base + (s * 2U)));
                gb[r][s].scale = sp & 0xFFFFU;
                gb[r][s + 1].scale = sp >> 16U;
                if (bp_base != nullptr) {
                  const std::uint32_t bp =
                      __ldg(reinterpret_cast<const std::uint32_t*>(bp_base + (s * 2U)));
                  gb[r][s].extra = bp & 0xFFFFU;
                  gb[r][s + 1].extra = bp >> 16U;
                } else {
                  gb[r][s].extra = 0U;
                  gb[r][s + 1].extra = 0U;
                }
              }
            }
          } else {
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
              for (int s = 0; s < kP; ++s) gb[r][s] = AffineGroupLoad(p, row[r], group_of(cc, s));
          }
        }
      };

      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      AffineGroupBits gq[kStages][2][kP] = {};
#pragma unroll
      for (int p_st = 0; p_st < kStages - 1; ++p_st) {
        if (static_cast<std::uint32_t>(p_st) < tile_stages) {
          issue(static_cast<std::uint32_t>(p_st), p_st);
          load_groups(static_cast<std::uint32_t>(p_st), gq[p_st]);
        } else {
          CpAsyncCommit();
        }
      }

      for (std::uint32_t st = 0; st < tile_stages; st += kStages) {
#pragma unroll
        for (int k = 0; k < kStages; ++k) {
          const std::uint32_t sk = st + static_cast<std::uint32_t>(k);
          if (sk >= tile_stages) break;
          CpAsyncWait<kStages - 2>();
          __syncthreads();
          const std::uint32_t nxt = sk + static_cast<std::uint32_t>(kStages - 1);
          const int nxt_slot = (k + kStages - 1) % kStages;
          if (nxt < tile_stages) {
            issue(nxt, nxt_slot);
            load_groups(nxt, gq[nxt_slot]);
          } else {
            CpAsyncCommit();
          }
          if (n0 < outputs) {
            const std::uint8_t* const at =
                staged + (static_cast<std::uint32_t>(k) * kPersistStageBytes);
            const uint4* const bsplit = xsplit + (static_cast<std::uint32_t>(k) * ring_parts);
            const float* const bsum = xsum + (static_cast<std::uint32_t>(k) * ring_sums);
            const std::uint32_t c0 = (ks_begin + sk) * kStageChunks;
#pragma unroll 1
            for (std::uint32_t u = 0; u < kStageChunks; ++u) {
              std::uint32_t w[2][4];
#pragma unroll
              for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int s = 0; s < kP; ++s) {
                  const std::uint32_t lr = g + (8U * static_cast<std::uint32_t>(r));
                  LoadSharedWords<kWpl>(
                      at + (lr * kPersistPitch) +
                          ((u * kAffineChunkBytes + (s * kGroupBytes) + (q * kWpl * 4U)) ^
                           AffineSwizzle<kP>(lr)),
                      &w[r][s * kWpl]);
                }
#pragma unroll
              for (int s = 0; s < kP; ++s) {
                AffineGroupValues gv[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                  AffineGroupBits bits;
                  const auto from = static_cast<int>((g << 2U) | u);
                  bits.scale = __shfl_sync(0xFFFFFFFFU, gq[k][r][s].scale, from);
                  bits.extra = __shfl_sync(0xFFFFFFFFU, gq[k][r][s].extra, from);
                  if constexpr (std::is_same_v<T, __nv_bfloat16> && kOffset) {
                    if (scale_elem == 2U) {
                      const float sv = __uint_as_float(bits.scale << 16U);
                      const float bv =
                          (p.biases != nullptr) ? __uint_as_float(bits.extra << 16U) : 0.0f;
                      constexpr float kBiasCentre = Element2<__nv_bfloat16>::kMagicValue + 8.0f;
                      gv[r] = {.s = sv,
                               .o = fmaf(8.0f, sv, bv),
                               .centre = decode::PackPair<__nv_bfloat16>(kBiasCentre, kBiasCentre)};
                    } else {
                      gv[r] = AffineGroupOf<T>(p, bits, group_of(c0 + u, s));
                    }
                  } else {
                    gv[r] = AffineGroupOf<T>(p, bits, group_of(c0 + u, s));
                  }
                }
                float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int l = 0; l < kWpl; ++l) {
                  const int i = (s * kWpl) + l;
                  const std::uint32_t slot = (((u * 4U) + static_cast<std::uint32_t>(i)) * 4U) + q;
                  uint4 bv = make_uint4(0U, 0U, 0U, 0U);
                  if (g < cols) bv = bsplit[(g * sub_words) + (slot ^ ((g & 1U) * 4U))];
                  const std::uint32_t xb[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                  for (int step = 0; step < 2; ++step) {
                    const int j0 = 2 * step;
                    const std::uint32_t af[4] = {CodePair<T>(w[0][i], j0, gv[0].centre),
                                                 CodePair<T>(w[1][i], j0, gv[1].centre),
                                                 CodePair<T>(w[0][i], j0 + 1, gv[0].centre),
                                                 CodePair<T>(w[1][i], j0 + 1, gv[1].centre)};
                    AffineMma<T>(part, af, xb[j0], xb[j0 + 1]);
                  }
                }
                acc[0] = fmaf(gv[0].s, part[0], acc[0]);
                acc[1] = fmaf(gv[0].s, part[1], acc[1]);
                acc[2] = fmaf(gv[1].s, part[2], acc[2]);
                acc[3] = fmaf(gv[1].s, part[3], acc[3]);
                if constexpr (kOffset) {
                  const std::uint32_t col0 = 2U * q;
                  if (col0 < cols && col0 % kParts == 0U) {
                    const float sv0 = bsum[((col0 / kParts) * kPersistSumSlots) + (u * kP) +
                                           static_cast<std::uint32_t>(s)];
                    acc[0] = fmaf(gv[0].o, sv0, acc[0]);
                    acc[2] = fmaf(gv[1].o, sv0, acc[2]);
                  }
                  if (col0 + 1U < cols && (col0 + 1U) % kParts == 0U) {
                    const float sv1 = bsum[(((col0 + 1U) / kParts) * kPersistSumSlots) + (u * kP) +
                                           static_cast<std::uint32_t>(s)];
                    acc[1] = fmaf(gv[0].o, sv1, acc[1]);
                    acc[3] = fmaf(gv[1].o, sv1, acc[3]);
                  }
                }
              }
            }
          }
        }
      }
      CpAsyncWait<0>();

      const bool whole_tile = (ks_begin == 0U && ks_end == k_steps);
      const bool non_last = (ks_end < k_steps);
      const std::uint32_t cta_stride = 64U * a.rows;

      const auto write_final = [&](std::uint32_t r_off, std::uint32_t t, float val) {
        const std::uint32_t n = n0 + r_off;
        if (n >= outputs || t >= a.rows) return;
        if constexpr (kScaled) val *= InversePow2(xscale[t]);
        y_base[(static_cast<std::uint64_t>(t) * y_stride) + n] = val * RowScale(p, first + n);
      };

      if (non_last) {
        float* const my_ws = prepared.ws_partials + (static_cast<std::uint64_t>(b) * cta_stride);
        const auto pub = [&](std::uint32_t r_off, std::uint32_t t, float val) {
          if (n0 + r_off >= outputs || t >= a.rows) return;
          my_ws[(t * 64U) + (warp * 16U) + r_off] = val;
        };
        if constexpr (kParts == 2) {
          pub(g, q, acc[0] + acc[1]);
          pub(g + 8U, q, acc[2] + acc[3]);
        } else {
          pub(g, 2U * q, acc[0]);
          pub(g, (2U * q) + 1U, acc[1]);
          pub(g + 8U, 2U * q, acc[2]);
          pub(g + 8U, (2U * q) + 1U, acc[3]);
        }
        __syncthreads();
        if (threadIdx.x == 0U) {
          __threadfence();
          atomicExch(&prepared.ws_ready[b], 1);
        }
      } else {
        std::uint32_t first_cta = b;
        if (!whole_tile) {
          const std::uint64_t tile_start = static_cast<std::uint64_t>(tile_n) * k_steps;
          first_cta = static_cast<std::uint32_t>((tile_start * num_ctas) / total_iters);
          while (first_cta + 1U < b && ((static_cast<std::uint64_t>(first_cta + 1U) * total_iters) /
                                        num_ctas) <= tile_start)
            ++first_cta;
          while (first_cta > 0U &&
                 ((static_cast<std::uint64_t>(first_cta) * total_iters) / num_ctas) > tile_start)
            --first_cta;
          if (threadIdx.x == 0U) {
            for (std::uint32_t c = first_cta; c < b; ++c) {
              while (atomicAdd(&prepared.ws_ready[c], 0) == 0) {
              }
            }
            __threadfence();
          }
          __syncthreads();
        }
        const auto finish = [&](std::uint32_t r_off, std::uint32_t t, float own) {
          if (n0 + r_off >= outputs || t >= a.rows) return;
          float sum = 0.0f;
          for (std::uint32_t c = first_cta; c < b; ++c) {
            sum += prepared.ws_partials[(static_cast<std::uint64_t>(c) * cta_stride) + (t * 64U) +
                                        (warp * 16U) + r_off];
          }
          sum += own;
          write_final(r_off, t, sum);
        };
        if constexpr (kParts == 2) {
          finish(g, q, acc[0] + acc[1]);
          finish(g + 8U, q, acc[2] + acc[3]);
        } else {
          finish(g, 2U * q, acc[0]);
          finish(g, (2U * q) + 1U, acc[1]);
          finish(g + 8U, 2U * q, acc[2]);
          finish(g + 8U, (2U * q) + 1U, acc[3]);
        }
      }
    }
  }
#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
#else
  (void)a;
  __trap();
#endif
}

// Non-persistent cluster-split-K multi-projection kernel for 2-4 sibling
// 4-bit affine projections (kP == 1 for group >= 128, kP == 2 for group == 64,
// kP == 4 for group == 32; zero-point or bias-mode kOffset) sharing one
// prepared single-part (Half1 or BF16) input (e.g. Q/K/V/gate or GDN
// QKV/gate/beta/alpha): ~92-reg AffineVectorKernel loop + DSMEM cluster
// reduction, zero ws_ready spin-waits and 1 AffinePrepareKernel (with fused
// act-order gather when permuted) for all projections.
template <class T, int kP = 1, bool kOffset = false>
__global__ void __launch_bounds__(kAffineWarps * 32) AffineClusterMultiKernel(const MultiArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  static_assert(kP == 1 || kP == 2 || kP == 4, "AffineClusterMultiKernel supports kP = 1, 2, or 4");
  constexpr int kStages = kAffineStages;
  constexpr std::uint32_t kStageChunks = kAffineStageChunks;
  constexpr std::uint32_t kTileRows = 16U;
  constexpr std::uint32_t kPitch = kAffinePitch;
  constexpr std::uint32_t kStageBytes = kTileRows * kPitch;
  constexpr std::uint32_t kTileOut = kAffineWarps * kTileRows;  // 64 outputs/block
  constexpr int kWpl = 4 / kP;
  constexpr std::uint32_t kGroupBytes = kAffineChunkBytes / kP;
  constexpr std::uint32_t kSumSlots = 16U;
  extern __shared__ __align__(16) std::uint8_t affine_shared[];

  const std::uint32_t bx = blockIdx.x;
  std::uint32_t proj = 0U;
  std::uint32_t proj_tile_off = 0U;
  std::uint32_t acc_tiles = 0U;
#pragma unroll
  for (std::uint32_t i = 0; i < kMaxMultiProjs; ++i) {
    if (i < a.num_projs && bx >= acc_tiles) {
      proj = i;
      proj_tile_off = acc_tiles;
    }
    acc_tiles += (i < a.num_projs ? ((a.outputs[i] + kTileOut - 1U) / kTileOut) : 0U);
  }
  const Operand p = a.w[proj];
  const std::uint32_t first = a.first[proj];
  const std::uint32_t outputs = a.outputs[proj];
  float* const y_base = a.y[proj];
  const std::uint64_t y_stride = a.y_stride[proj];

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;
  const std::uint32_t n0 = ((bx - proj_tile_off) * kTileOut) + (warp * kTileRows);
  const std::uint32_t chunks = p.k / kAffineChunk;
  const std::uint32_t pairs = (chunks + 1U) / 2U;
  const auto part_begin = [&](std::uint32_t s) {
    return min(2U * ((s * pairs) / gridDim.y), chunks);
  };
  const std::uint32_t c = part_begin(blockIdx.y);
  const std::uint32_t c_end = n0 < outputs ? part_begin(blockIdx.y + 1U) : c;
  const std::uint32_t stages = (c_end - c + kStageChunks - 1U) / kStageChunks;
  const std::uint32_t block_stages =
      (part_begin(blockIdx.y + 1U) - c + kStageChunks - 1U) / kStageChunks;

  std::uint32_t row[2];
  row[0] = first + min(n0 + g, outputs - 1U);
  row[1] = first + min(n0 + g + 8U, outputs - 1U);

  std::uint8_t* const staged = affine_shared + (warp * kStages * kStageBytes);
  const std::uint32_t copy_row = lane >> 4U;
  const std::uint32_t copy_byte = (lane & 15U) * 16U;
  const std::uint32_t cols = a.rows;
  constexpr std::uint32_t kSubWords = kStageChunks * 16U;
  const std::uint32_t ring_parts = cols * kSubWords;
  const std::uint32_t ring_sums = kOffset ? (a.rows * kSumSlots) : 0U;
  uint4* const xsplit =
      reinterpret_cast<uint4*>(affine_shared + (kAffineWarps * kStages * kStageBytes));
  float* const xsum = reinterpret_cast<float*>(xsplit + (kStages * ring_parts));
  const std::uint32_t num_orders = a.permuted ? a.num_orders : 1U;
  const std::uint32_t ord_idx = a.permuted ? a.order_idx[proj] : 0U;
  const AffinePrepared prepared = AffinePreparedAt(a.prepared, p.k, a.rows, num_orders);
  const uint4* const proj_parts =
      prepared.parts + (static_cast<std::uint64_t>(ord_idx) * prepared.parts_per_input);
  const float* const proj_sums =
      kOffset
          ? (prepared.sums + (static_cast<std::uint64_t>(ord_idx) * a.rows * prepared.sums_per_row))
          : nullptr;

  const std::uint8_t* copy_src[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t lr = (2U * static_cast<std::uint32_t>(i)) + copy_row;
    const std::uint32_t out = min(n0 + lr, outputs - 1U);
    copy_src[i] = p.data + ((first + out) * static_cast<std::uint64_t>(p.row_bytes)) + copy_byte;
  }

  const std::uint8_t scale_elem = p.scale_type & kAffineScaleElement;
  const bool p_has_zp = (p.scale_type & kAffineZeroPoint) != 0U;
  const bool p_has_zp_buf = p_has_zp && p.biases != nullptr;
  const std::uint64_t p_zero_row = (((p.k / p.group) * 4U) + 7U) / 8U;
  const bool pair16 =
      (kP >= 2) && (scale_elem != 3U) && !p_has_zp &&
      ((reinterpret_cast<std::uintptr_t>(p.scales) & 3U) == 0U) &&
      ((p.scale_row_bytes & 3U) == 0U) &&
      (p.biases == nullptr || ((reinterpret_cast<std::uintptr_t>(p.biases) & 3U) == 0U));
  const std::uint8_t* scale_row_ptr[2];
  const std::uint8_t* bias_row_ptr[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const std::uint64_t off =
        static_cast<std::uint64_t>(row[r]) * static_cast<std::uint64_t>(p.scale_row_bytes);
    scale_row_ptr[r] = p.scales + off;
    bias_row_ptr[r] =
        p.biases != nullptr
            ? (p.biases + (p_has_zp ? static_cast<std::uint64_t>(row[r]) * p_zero_row : off))
            : nullptr;
  }
  const bool fast_g128 = (kP == 1) && (p.group == kAffineChunk);
  const std::uint32_t scale_stride = (scale_elem == 3U) ? 4U : 2U;
  const auto group_of = [&](std::uint32_t cc, int s) -> std::uint32_t {
    if constexpr (kP == 1) {
      return fast_g128 ? cc : ((cc * kAffineChunk) / p.group);
    } else {
      return (cc * static_cast<std::uint32_t>(kP)) + static_cast<std::uint32_t>(s);
    }
  };

  const auto issue_codes = [&](std::uint32_t st) {
    const std::uint32_t c0 = c + (st * kStageChunks);
    if (st < stages && c0 + (copy_byte / kAffineChunkBytes) < c_end) {
      std::uint8_t* const to = staged + ((st % kStages) * kStageBytes);
      const std::uint64_t k_off = static_cast<std::uint64_t>(c0) * kAffineChunkBytes;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t lr = (2U * static_cast<std::uint32_t>(i)) + copy_row;
        CpAsync16(to + (lr * kPitch) + (copy_byte ^ AffineSwizzle<kP>(lr)), copy_src[i] + k_off);
      }
      if ((copy_byte & 127U) == 0U && st + 1U < stages) {
        const std::uint32_t c_next = c0 + kStageChunks;
        if (c_next + (copy_byte / kAffineChunkBytes) < c_end) {
          const std::uint64_t k_off_next = static_cast<std::uint64_t>(c_next) * kAffineChunkBytes;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            asm volatile("prefetch.global.L2 [%0];" : : "l"(copy_src[i] + k_off_next));
          }
        }
      }
    }
  };
  const auto issue_prepared = [&](std::uint32_t st) {
    if (st < block_stages) {
      const std::uint32_t c0 = c + (st * kStageChunks);
      uint4* const xto = xsplit + ((st % kStages) * ring_parts);
      const std::uint32_t c_blk_end = part_begin(blockIdx.y + 1U);
      for (std::uint32_t i = threadIdx.x; i < ring_parts; i += kAffineWarps * 32U) {
        const std::uint32_t j = i & 63U;
        const std::uint32_t col = i >> 6U;
        const std::uint32_t cc = c0 + (j >> 4U);
        if (cc >= c_blk_end) continue;
        CpAsync16Ca(
            xto + (i - j) + (j ^ ((col & 1U) * 4U)),
            proj_parts + (((static_cast<std::uint64_t>(col) * chunks) + cc) * 16U) + (j & 15U));
      }
      if constexpr (kOffset) {
        constexpr std::uint32_t kSumShift = 4U;
        float* const sums_to = xsum + ((st % kStages) * ring_sums);
        for (std::uint32_t i = threadIdx.x; i < ring_sums; i += kAffineWarps * 32U) {
          const std::uint32_t j = i & (kSumSlots - 1U);
          const std::uint32_t t = i >> kSumShift;
          const std::uint32_t cc = c0 + (j / kP);
          if (j >= kStageChunks * kP || cc >= c_blk_end) continue;
          CpAsync4(sums_to + i, proj_sums + (t * prepared.sums_per_row) + (cc * kP) + (j % kP));
        }
      }
    }
  };
  const auto issue = [&](std::uint32_t st) {
    issue_codes(st);
    issue_prepared(st);
    CpAsyncCommit();
  };

  const auto prefetch_groups = [&](std::uint32_t st) {
    if (q == 0U && st < stages && (st == 0U || (st & 3U) == 0U)) {
      const std::uint32_t cc = c + (st * kStageChunks);
      if (cc < c_end) {
        const std::uint64_t g_off = static_cast<std::uint64_t>(group_of(cc, 0)) * scale_stride;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          asm volatile("prefetch.global.L2 [%0];" : : "l"(scale_row_ptr[r] + g_off));
          if (!p_has_zp && bias_row_ptr[r] != nullptr) {
            asm volatile("prefetch.global.L2 [%0];" : : "l"(bias_row_ptr[r] + g_off));
          }
        }
      }
    }
  };
  const auto load_groups = [&](std::uint32_t st, AffineGroupBits(&gb)[2][kP]) {
    const std::uint32_t cc = c + (st * kStageChunks) + q;
    if (st < stages && cc < c_end) {
      if constexpr (kP == 1) {
        const std::uint32_t gg = group_of(cc, 0);
        const std::uint64_t s_off = static_cast<std::uint64_t>(gg) * scale_stride;
        const std::uint64_t z_off = static_cast<std::uint64_t>(gg >> 1U);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          gb[r][0].scale = AffineScalarBits(scale_row_ptr[r] + s_off, scale_elem);
          if (p_has_zp_buf) {
            gb[r][0].extra = __ldg(bias_row_ptr[r] + z_off);
          } else if (!p_has_zp && bias_row_ptr[r] != nullptr) {
            gb[r][0].extra = AffineScalarBits(bias_row_ptr[r] + s_off, scale_elem);
          } else {
            gb[r][0].extra = 0U;
          }
        }
      } else if (pair16) {
        const std::uint64_t g_off = static_cast<std::uint64_t>(group_of(cc, 0)) * 2U;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const std::uint8_t* const sp_base = scale_row_ptr[r] + g_off;
          const std::uint8_t* const bp_base =
              bias_row_ptr[r] != nullptr ? (bias_row_ptr[r] + g_off) : nullptr;
#pragma unroll
          for (int s = 0; s < kP; s += 2) {
            const std::uint32_t s_off = static_cast<std::uint32_t>(s) * 2U;
            const std::uint32_t sp = __ldg(reinterpret_cast<const std::uint32_t*>(sp_base + s_off));
            gb[r][s].scale = sp & 0xFFFFU;
            gb[r][s + 1].scale = sp >> 16U;
            if (bp_base != nullptr) {
              const std::uint32_t bp =
                  __ldg(reinterpret_cast<const std::uint32_t*>(bp_base + s_off));
              gb[r][s].extra = bp & 0xFFFFU;
              gb[r][s + 1].extra = bp >> 16U;
            } else {
              gb[r][s].extra = 0U;
              gb[r][s + 1].extra = 0U;
            }
          }
        }
      } else {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
          for (int s = 0; s < kP; ++s) {
            gb[r][s] = AffineGroupLoad(p, row[r], group_of(cc, s));
          }
        }
      }
    }
  };

  // Prefetch stage-0 weight addresses to L2 before PDL wait (CCTL only, zero
  // early global loads before ACQBULK per RE-069).
  AffineGroupBits gq[kStages][2][kP] = {};
  if (c < c_end && (copy_byte % 128U) == 0U) {
    const std::uint64_t k_off0 = static_cast<std::uint64_t>(c) * kAffineChunkBytes;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      asm volatile("prefetch.global.L2 [%0];" : : "l"(copy_src[i] + k_off0));
    }
  }
  prefetch_groups(0U);
  cudaGridDependencySynchronize();
  asm volatile("" : : : "memory");
  issue(0U);
  load_groups(0U, gq[0]);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (std::uint32_t st = 0; st < block_stages; st += kStages) {
#pragma unroll
    for (int k = 0; k < kStages; ++k) {
      const std::uint32_t sk = st + static_cast<std::uint32_t>(k);
      if (sk >= block_stages) break;
      CpAsyncWait<0>();
      __syncthreads();
      issue(sk + 1U);
      load_groups(sk + 1U, gq[(k + 1) % kStages]);
      prefetch_groups(sk + 2U);
      if (sk < stages) {
        const std::uint8_t* const at = staged + (static_cast<std::uint32_t>(k) * kStageBytes);
        const uint4* const bsplit = xsplit + (static_cast<std::uint32_t>(k) * ring_parts);
        const float* const bsum =
            kOffset ? (xsum + (static_cast<std::uint32_t>(k) * ring_sums)) : nullptr;
        const std::uint32_t c0 = c + (sk * kStageChunks);
#pragma unroll 1
        for (std::uint32_t u = 0; u < kStageChunks; ++u) {
          if (c0 + u >= c_end) break;
          std::uint32_t w[2][4];
#pragma unroll
          for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int s = 0; s < kP; ++s) {
              const std::uint32_t lr = g + (8U * static_cast<std::uint32_t>(r));
              LoadSharedWords<kWpl>(
                  at + (lr * kPitch) +
                      ((((u * kAffineChunkBytes) + (s * kGroupBytes) + (q * kWpl * 4U)) ^
                        AffineSwizzle<kP>(lr))),
                  &w[r][s * kWpl]);
            }
          }
          const auto from = static_cast<int>((g << 2U) | u);
#pragma unroll
          for (int s = 0; s < kP; ++s) {
            AffineGroupValues gv[2];
            const std::uint32_t gg = group_of(c0 + u, s);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              AffineGroupBits bits;
              bits.scale = __shfl_sync(0xFFFFFFFFU, gq[k][r][s].scale, from);
              bits.extra = __shfl_sync(0xFFFFFFFFU, gq[k][r][s].extra, from);
              if constexpr (std::is_same_v<T, __nv_bfloat16> && kOffset) {
                if (scale_elem == 2U) {
                  const float sv = __uint_as_float(bits.scale << 16U);
                  const float bv =
                      (p.biases != nullptr) ? __uint_as_float(bits.extra << 16U) : 0.0f;
                  gv[r] = {.s = sv,
                           .o = fmaf(8.0f, sv, bv),
                           .centre = Element2<__nv_bfloat16>::kMagic | 8U | (8U << 16U)};
                } else {
                  gv[r] = AffineGroupOf<T>(p, bits, gg);
                }
              } else if constexpr (kP == 1 && !kOffset) {
                if (fast_g128 && (scale_elem == 1U || scale_elem == 2U) && p_has_zp) {
                  const float sv =
                      (scale_elem == 2U)
                          ? __uint_as_float(bits.scale << 16U)
                          : __half2float(__ushort_as_half(static_cast<unsigned short>(bits.scale)));
                  const std::uint32_t z =
                      p_has_zp_buf
                          ? ((gg & 1U) != 0U ? ((bits.extra >> 4U) & 15U) : (bits.extra & 15U))
                          : 8U;
                  gv[r] = {.s = sv, .o = 0.0f, .centre = Element2<T>::kMagic | z | (z << 16U)};
                } else {
                  gv[r] = AffineGroupOf<T>(p, bits, gg);
                }
              } else {
                gv[r] = AffineGroupOf<T>(p, bits, gg);
              }
            }
            float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int l = 0; l < kWpl; ++l) {
              const int i = (s * kWpl) + l;
              const std::uint32_t slot = (((u * 4U) + static_cast<std::uint32_t>(i)) * 4U) + q;
              uint4 bv = make_uint4(0U, 0U, 0U, 0U);
              if (g < cols) bv = bsplit[(g * kSubWords) + (slot ^ ((g & 1U) * 4U))];
              const std::uint32_t xb[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
              for (int step = 0; step < 2; ++step) {
                const int j0 = 2 * step;
                const std::uint32_t af[4] = {CodePair<T>(w[0][i], j0, gv[0].centre),
                                             CodePair<T>(w[1][i], j0, gv[1].centre),
                                             CodePair<T>(w[0][i], j0 + 1, gv[0].centre),
                                             CodePair<T>(w[1][i], j0 + 1, gv[1].centre)};
                AffineMma<T>(part, af, xb[j0], xb[j0 + 1]);
              }
            }
            acc[0] = fmaf(gv[0].s, part[0], acc[0]);
            acc[1] = fmaf(gv[0].s, part[1], acc[1]);
            acc[2] = fmaf(gv[1].s, part[2], acc[2]);
            acc[3] = fmaf(gv[1].s, part[3], acc[3]);
            if constexpr (kOffset) {
              const std::uint32_t c0_col = 2U * q;
              const float s0 =
                  c0_col < cols
                      ? bsum[(c0_col * kSumSlots) + (u * kP) + static_cast<std::uint32_t>(s)]
                      : 0.0f;
              const float s1 =
                  (c0_col + 1U) < cols
                      ? bsum[((c0_col + 1U) * kSumSlots) + (u * kP) + static_cast<std::uint32_t>(s)]
                      : 0.0f;
              acc[0] = fmaf(gv[0].o, s0, acc[0]);
              acc[1] = fmaf(gv[0].o, s1, acc[1]);
              acc[2] = fmaf(gv[1].o, s0, acc[2]);
              acc[3] = fmaf(gv[1].o, s1, acc[3]);
            }
          }
        }
      }
    }
  }
  CpAsyncWait<0>();
  cudaTriggerProgrammaticLaunchCompletion();

  const bool lead = n0 < outputs;
  if (gridDim.y > 1U) {
    float* const mine = reinterpret_cast<float*>(affine_shared);
    const auto at = [&](std::uint32_t r, std::uint32_t t) {
      return (((warp * a.rows) + t) * kTileRows) + r;
    };
    __syncthreads();
    if (lead) {
      const std::uint32_t t0 = 2U * q;
      if (t0 < a.rows) {
        mine[at(g, t0)] = acc[0];
        mine[at(g + 8U, t0)] = acc[2];
      }
      if (t0 + 1U < a.rows) {
        mine[at(g, t0 + 1U)] = acc[1];
        mine[at(g + 8U, t0 + 1U)] = acc[3];
      }
    }
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    if (lead && cluster.block_rank() == 0U) {
      for (std::uint32_t idx = lane; idx < kTileRows * a.rows; idx += 32U) {
        const std::uint32_t r = idx % kTileRows;
        const std::uint32_t t = idx / kTileRows;
        if (n0 + r >= outputs) continue;
        float val = mine[at(r, t)];
        for (std::uint32_t b = 1U; b < gridDim.y; ++b) {
          const float* other = cluster.map_shared_rank(mine, b);
          val += other[at(r, t)];
        }
        y_base[(static_cast<std::uint64_t>(t) * y_stride) + n0 + r] =
            val * RowScale(p, first + n0 + r);
      }
    }
    cluster.sync();
    return;
  }
  if (!lead) return;
  const auto write_direct = [&](std::uint32_t r, std::uint32_t t, float val) {
    const std::uint32_t n = n0 + r;
    if (n >= outputs || t >= a.rows) return;
    y_base[(static_cast<std::uint64_t>(t) * y_stride) + n] = val * RowScale(p, first + n);
  };
  write_direct(g, 2U * q, acc[0]);
  write_direct(g, (2U * q) + 1U, acc[1]);
  write_direct(g + 8U, 2U * q, acc[2]);
  write_direct(g + 8U, (2U * q) + 1U, acc[3]);
#else
  (void)a;
  __trap();
#endif
}

template <class T, int kP = 1, bool kOffset = false>
bool TryLaunchAffineClusterMulti(const MultiArgs& a, int sms, cudaStream_t s,
                                 const std::uint32_t* const (&orders)[kMaxMultiProjs],
                                 std::uint32_t num_orders) {
  if (a.rows < 1U || a.rows > 8U || num_orders < 1U || num_orders > kMaxMultiProjs) return false;
  if (a.prepared == nullptr || reinterpret_cast<std::uintptr_t>(a.prepared) % 16U != 0 ||
      a.prepared_bytes < AffinePreparedBytes(a.w[0].k, a.rows, num_orders))
    return false;
  static std::atomic<int> optin_cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  std::uint32_t optin = 0U;
  if (device < 16 && optin_cache[device].load(std::memory_order_relaxed) != 0) {
    const int v = optin_cache[device].load(std::memory_order_relaxed);
    optin = v > 0 ? static_cast<std::uint32_t>(v) : 0U;
  } else {
    int raw = 0;
    const bool ok =
        cudaDeviceGetAttribute(&raw, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
            cudaSuccess &&
        static_cast<std::uint32_t>(raw) >= kAffineSharedBytes<1> &&
        cudaFuncSetAttribute(AffineClusterMultiKernel<T, kP, kOffset>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, raw) == cudaSuccess;
    if (device < 16) optin_cache[device].store(ok ? raw : -1, std::memory_order_relaxed);
    optin = ok ? static_cast<std::uint32_t>(raw) : 0U;
  }
  if (optin == 0U) return false;
  const std::uint32_t ring_parts_bytes = kAffineStages * a.rows * kAffineStageChunks * 256U;
  const std::uint32_t ring_sums_bytes =
      kOffset ? (kAffineStages * a.rows * 16U * static_cast<std::uint32_t>(sizeof(float))) : 0U;
  const std::uint32_t smem = kAffineSharedBytes<1> + ring_parts_bytes + ring_sums_bytes;
  if (smem > optin) return false;
  constexpr std::uint32_t kTileOut = kAffineWarps * 16U;
  std::uint32_t total_tiles = 0U;
  for (std::uint32_t i = 0; i < a.num_projs; ++i)
    total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
  if (total_tiles == 0U) return false;
  const std::uint32_t chunks = a.w[0].k / kAffineChunk;
  const std::uint64_t slots = static_cast<std::uint64_t>(std::max(sms, 1)) * 2U;
  std::uint32_t cluster = 1U;
  double best_use = -1.0;
  for (std::uint32_t c = 1U; c <= 4U; c *= 2U) {
    if (c > 1U && chunks < c * 16U) break;
    const std::uint64_t blocks = static_cast<std::uint64_t>(total_tiles) * c;
    const std::uint64_t waves = (blocks + slots - 1U) / slots;
    const double use = static_cast<double>(blocks) / static_cast<double>(waves * slots);
    if (use > best_use + 0.03) {
      best_use = use;
      cluster = c;
    }
  }
  constexpr std::uint32_t kPrepChunks = AffinePrepareBlockChunks<T>();
  const dim3 prep_grid((chunks + kPrepChunks - 1U) / kPrepChunks, a.rows, num_orders);
  if (!AffineLaunch<AffinePrepareBlockThreads<T>()>(
          AffinePrepareKernel<T, kP, kOffset>, prep_grid, 0, s, 1U, a.x, a.x, a.x_stride, a.w[0].k,
          a.rows, a.prepared, orders[0], orders[1], orders[2], orders[3]))
    return false;
  return AffineLaunch(AffineClusterMultiKernel<T, kP, kOffset>, dim3(total_tiles, cluster), smem, s,
                      cluster, a);
}

template <class T, int kP, bool kOffset>
std::uint32_t AffinePersistMultiOptin() {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v != 0) return v > 0 ? static_cast<std::uint32_t>(v) : 0U;
  }
  int optin = 0;
  const bool ok =
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
          cudaSuccess &&
      static_cast<std::uint32_t>(optin) >= kPersistCodesBytes &&
      cudaFuncSetAttribute(AffinePersistentMultiKernel<T, kP, kOffset>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, optin) == cudaSuccess;
  if (device < 16) cache[device].store(ok ? optin : -1, std::memory_order_relaxed);
  return ok ? static_cast<std::uint32_t>(optin) : 0U;
}

template <class T, int kP, bool kOffset>
bool TryLaunchAffinePersistentMulti(const MultiArgs& a, int sms, cudaStream_t s,
                                    const std::uint32_t* order = nullptr) {
  const std::uint32_t max_ctas = static_cast<std::uint32_t>(std::max(sms, 0)) *
                                 static_cast<std::uint32_t>(kPersistBlocksPerSm);
  if (max_ctas < 1U || max_ctas > kAffinePersistMaxCtas) return false;
  if (a.rows * Element2<T>::kParts > 8U) return false;
  if (a.w[0].k % (kPersistStageChunks * kAffineChunk) != 0U) return false;
  if (a.prepared == nullptr || reinterpret_cast<std::uintptr_t>(a.prepared) % 16U != 0 ||
      a.prepared_bytes < AffinePreparedBytes(a.w[0].k, a.rows, 1U))
    return false;
  const std::uint32_t optin = AffinePersistMultiOptin<T, kP, kOffset>();
  if (optin == 0U) return false;
  const std::uint32_t ring_parts = a.rows * Element2<T>::kParts * kPersistStageChunks * 16U;
  const std::uint32_t ring_sums = kOffset ? a.rows * kPersistSumSlots : 0U;
  const std::uint32_t smem = kPersistCodesBytes +
                             (kPersistStages * ((ring_parts * 16U) + (ring_sums * 4U))) +
                             AffineScaleBytes<T>(1U, a.rows);
  if (smem > optin || (smem * static_cast<std::uint32_t>(kPersistBlocksPerSm)) > optin)
    return false;
  int active = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &active, AffinePersistentMultiKernel<T, kP, kOffset>, kPersistWarps * 32,
          static_cast<std::size_t>(smem)) != cudaSuccess ||
      active < kPersistBlocksPerSm)
    return false;
  constexpr std::uint32_t kTileOut = kPersistWarps * 16U;
  std::uint32_t total_n_tiles = 0U;
  for (std::uint32_t i = 0; i < a.num_projs; ++i)
    total_n_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
  const std::uint32_t k_steps = (a.w[0].k / kAffineChunk) / kPersistStageChunks;
  const std::uint64_t total_iters = static_cast<std::uint64_t>(total_n_tiles) * k_steps;
  if (total_iters == 0U) return false;
  const auto grid_x = static_cast<std::uint32_t>(std::min<std::uint64_t>(max_ctas, total_iters));
  constexpr std::uint32_t kPrepChunks = AffinePrepareBlockChunks<T>();
  const dim3 prep_grid((a.w[0].k / kAffineChunk + kPrepChunks - 1U) / kPrepChunks, a.rows, 1U);
  if (!AffineLaunch<AffinePrepareBlockThreads<T>()>(
          AffinePrepareKernel<T, kP, kOffset>, prep_grid, 0, s, 1U, a.x, a.x, a.x_stride, a.w[0].k,
          a.rows, a.prepared, order, order, static_cast<const std::uint32_t*>(nullptr),
          static_cast<const std::uint32_t*>(nullptr)))
    return false;
  return AffineLaunch<kPersistWarps * 32U>(AffinePersistentMultiKernel<T, kP, kOffset>,
                                           dim3(grid_x, 1U, 1U), smem, s, 1U, a);
}

// Q35-MLX-PF2 / Track2-MLX: 4-bit affine grouped pipe at 64x128x64 (3-stage,
// 39-42 KiB, 2 CTAs/SM) and 128x128x64 (2-stage, 42-44 KiB, 2 CTAs/SM, 2x
// weight reuse when mean pairs per expert >= 48) with 2x4 warp tiling,
// XOR-swizzled conflict-free A & B codes, uint4 8-group scale/bias register
// cache, and direct-to-MMA-register decode.
// Bit-identical to GroupedPipeKernel<AffineSplit, kGlu> and
// TileKernel<AffineSplit, 64, true, true>: same BF16 rounding of inputs and of
// fmaf(s, q, b), same m16n8k16 MMAs in ascending k order, same row scale and
// (for kGlu) GgmlFastSwiGlu epilogue.
inline constexpr int kAfPipeBM = static_cast<int>(kAffineGroupedPipeBM);
inline constexpr int kAfPipeBMWide = static_cast<int>(kAffineGroupedPipeBMWide);
inline constexpr int kAfPipeBN = 128;
inline constexpr int kAfPipeBK = 64;
inline constexpr int kAfPipeThreads = 256;

inline std::uint32_t GroupedPipeSplitM(std::uint32_t pairs, std::uint32_t experts,
                                       std::uint32_t bm) {
  if (experts == 0) return 1;
  const std::uint64_t denom = static_cast<std::uint64_t>(bm) * experts;
  const std::uint64_t tiles = ((4ULL * pairs) + denom - 1ULL) / denom;
  return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(tiles, 1, 32));
}

__device__ __forceinline__ std::uint32_t SplatBf16Half(std::uint32_t word, bool hi) {
  const std::uint32_t h = hi ? (word >> 16U) : (word & 0xFFFFU);
  return h | (h << 16U);
}

__device__ __forceinline__ std::uint32_t AffineDecodePairBf16Codes(std::uint32_t q_lo,
                                                                   std::uint32_t q_hi,
                                                                   std::uint32_t s2_bits,
                                                                   std::uint32_t b2_bits) {
  constexpr std::uint32_t kMagic =
      0x43004300U;  // 128.0f in each BF16 (ULP = 1.0f, exact for 0..63)
  const std::uint32_t m_bits = (q_lo | (q_hi << 16U)) | kMagic;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  std::uint32_t q_bits = 0U;
  std::uint32_t out = 0U;
  asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(q_bits) : "r"(m_bits), "r"(kMagic));
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(out) : "r"(q_bits), "r"(s2_bits), "r"(b2_bits));
  return out;
#else
  __nv_bfloat162 m, magic, s2, b2;
  memcpy(&m, &m_bits, 4);
  memcpy(&magic, &kMagic, 4);
  memcpy(&s2, &s2_bits, 4);
  memcpy(&b2, &b2_bits, 4);
  const __nv_bfloat162 r = __hfma2(__hsub2(m, magic), s2, b2);
  std::uint32_t out = 0U;
  memcpy(&out, &r, 4);
  return out;
#endif
}

__device__ __forceinline__ std::uint32_t AffineDecodePairBf16(std::uint32_t byte_val,
                                                              std::uint32_t s2_bits,
                                                              std::uint32_t b2_bits) {
  return AffineDecodePairBf16Codes(byte_val & 0x0FU, (byte_val >> 4U) & 0x0FU, s2_bits, b2_bits);
}

__device__ __forceinline__ std::uint32_t AffineDecodePairBf16Zp(std::uint32_t byte_val,
                                                                std::uint32_t s2_bits,
                                                                std::uint32_t ctr2_bits) {
  constexpr std::uint32_t kMagic = 0x43004300U;  // 128.0f in each BF16 (ULP = 1.0f)
  const std::uint32_t m_bits = (((byte_val | (byte_val << 12U)) & 0x000F000FU) | kMagic);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  std::uint32_t q_bits = 0U;
  std::uint32_t out = 0U;
  asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(q_bits) : "r"(m_bits), "r"(ctr2_bits));
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(out) : "r"(q_bits), "r"(s2_bits));
  return out;
#else
  __nv_bfloat162 m, ctr, s2;
  memcpy(&m, &m_bits, 4);
  memcpy(&ctr, &ctr2_bits, 4);
  memcpy(&s2, &s2_bits, 4);
  const __nv_bfloat162 r = __hmul2(__hsub2(m, ctr), s2);
  std::uint32_t out = 0U;
  memcpy(&out, &r, 4);
  return out;
#endif
}

__device__ __forceinline__ std::uint32_t PackBf16PairF32(float lo, float hi) {
  const __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
  std::uint32_t out = 0U;
  memcpy(&out, &r, 4);
  return out;
}

template <int kBits>
__host__ __device__ constexpr int AffinePipeCodeStride() {
  return ((8 * kBits) + 15) & ~15;
}

template <int kBM, int kStages, bool kBf16Scale, int kBits = 4>
__host__ __device__ constexpr std::uint32_t AffineGroupedPipeSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kAfPipeBK * sizeof(__nv_bfloat16)) +
                                    (kStages * kAfPipeBN * AffinePipeCodeStride<kBits>()) +
                                    (kStages * kAfPipeBN * (kBf16Scale ? 1 : 2) * sizeof(uint2)));
}

__global__ void AffineMoeCombineInitKernel(const float* __restrict__ shared,
                                           const float* __restrict__ shared_gate,
                                           float* __restrict__ out, std::uint32_t width,
                                           std::uint64_t out_stride, std::uint64_t total_elems) {
  const std::uint64_t idx4 = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const std::uint64_t elem = idx4 * 4ULL;
  if (elem >= total_elems) return;
  const bool vec4_aligned = (out_stride == width) && ((width & 3U) == 0U) &&
                            ((reinterpret_cast<std::uintptr_t>(out) & 15U) == 0U) &&
                            ((reinterpret_cast<std::uintptr_t>(shared) & 15U) == 0U);
  if (vec4_aligned && (elem + 4ULL) <= total_elems) {
    const float4 sv = __ldg(reinterpret_cast<const float4*>(shared + elem));
    float4 acc = sv;
    if (shared_gate != nullptr) {
      const std::uint32_t tok = static_cast<std::uint32_t>(elem / width);
      const float g = 1.0f / (1.0f + __expf(-__ldg(shared_gate + tok)));
      acc = make_float4(sv.x * g, sv.y * g, sv.z * g, sv.w * g);
    }
    *reinterpret_cast<float4*>(out + elem) = acc;
  } else {
    for (std::uint64_t i = elem; i < elem + 4ULL && i < total_elems; ++i) {
      const std::uint32_t tok = static_cast<std::uint32_t>(i / width);
      const std::uint32_t col = static_cast<std::uint32_t>(i % width);
      float v = __ldg(shared + i);
      if (shared_gate != nullptr) {
        const float g = 1.0f / (1.0f + __expf(-__ldg(shared_gate + tok)));
        v *= g;
      }
      out[(static_cast<std::uint64_t>(tok) * out_stride) + col] = v;
    }
  }
}

__device__ __forceinline__ void RedAddF32(float* dst, float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" : : "l"(dst), "f"(val) : "memory");
#else
  atomicAdd(dst, val);
#endif
}

template <int kBM, int kStages, bool kGlu, bool kBf16In = false, bool kBf16Scale = true,
          bool kBf16Out = false, bool kCombine = false, int kBits = 4>
__global__ void __launch_bounds__(kAfPipeThreads,
                                  (kBM == 128 && (kStages > 2 || kBits == 8)) ? 1 : 2)
    AffineGroupedPipeKernel(const Args a) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  constexpr int kMt = (kBM / 2) / 16;  // 4 (64 M-rows/warp) for BM=128, 2 (32 M-rows/warp) for 64
  constexpr int kNt = 4;               // 32 N-cols/warp (4 warps along N)
  constexpr int kSbRowStride = kBf16Scale ? 1 : 2;
  constexpr std::uint32_t kStageBytes = static_cast<std::uint32_t>(8 * kBits);
  constexpr std::uint32_t kCodeStride = static_cast<std::uint32_t>(AffinePipeCodeStride<kBits>());
  extern __shared__ __align__(16) std::uint8_t grouped_smem[];
  auto* const as_base = reinterpret_cast<__nv_bfloat16*>(grouped_smem);
  std::uint8_t* const b_codes_base =
      grouped_smem + (kStages * kBM * kAfPipeBK * sizeof(__nv_bfloat16));
  auto* const b_sb_base =
      reinterpret_cast<uint2*>(b_codes_base + (kStages * kAfPipeBN * kCodeStride));
  const auto as_stage = [&](int stage) -> __nv_bfloat16* {
    return as_base + (stage * kBM * kAfPipeBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return b_codes_base + (stage * kAfPipeBN * kCodeStride);
  };
  const auto sb_stage = [&](int stage) -> uint2* {
    return b_sb_base + (stage * kAfPipeBN * kSbRowStride);
  };

  const bool use_tiles = (a.tile_descs != nullptr && a.tile_count != nullptr &&
                          a.tile_m == static_cast<std::uint32_t>(kBM));
  std::uint32_t iter = 0;
  std::uint32_t iter_end = 0;
  std::uint32_t iter_step = 1;
  std::uint32_t sparse_e = 0;
  std::uint32_t sparse_end = 0;
  if (use_tiles) {
    const std::uint32_t total_tiles = __ldg(a.tile_count);
    if (blockIdx.y >= total_tiles) return;
    iter = blockIdx.y;
    iter_end = total_tiles;
    iter_step = gridDim.y;
  } else {
    sparse_e = blockIdx.z;
    const std::int32_t lo = __ldg(a.offsets + sparse_e);
    const std::int32_t hi = __ldg(a.offsets + sparse_e + 1);
    const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
    sparse_end = hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
    iter = begin + (blockIdx.y * static_cast<std::uint32_t>(kBM));
    if (iter >= sparse_end) return;
    iter_end = sparse_end;
    iter_step = gridDim.y * static_cast<std::uint32_t>(kBM);
  }

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t n_tile =
      (kCombine && use_tiles) ? ((blockIdx.z * gridDim.x) + blockIdx.x) : blockIdx.x;
  const std::uint32_t n0 = n_tile * (kGlu ? kAfPipeBN / 2 : kAfPipeBN);
  if (kCombine && use_tiles && n0 >= a.outputs) return;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;  // 0..1 (2 warps along M)
  const std::uint32_t wn = warp_id & 3U;   // 0..3 (4 warps along N)
  const std::uint32_t g = lane >> 2U;      // 0..7
  const std::uint32_t q = lane & 3U;       // 0..3

  // B loader geometry: 2 threads/row (br = tid >> 1, half = tid & 1), 16B copy/thread.
  // For kGlu, each warp's 32 B rows hold 16 gate rows (nt = 0, 1) followed by
  // the same 16 up rows (nt = 2, 3) so SwiGLU runs purely in registers.
  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const bool b_up = kGlu && ((br & 16U) != 0U);
  const std::uint32_t bn = kGlu ? (n0 + ((br >> 5U) * 16U) + (br & 15U)) : (n0 + br);
  const bool b_live = bn < a.outputs;
  const std::uint32_t b_row = (b_up ? a.first2 : a.first) + (b_live ? bn : 0U);
  const std::uint32_t swz_half = half ^ ((br >> 2U) & 1U);
  const std::uint32_t swz8 = (br >> 1U) & 3U;

  // A loader geometry (kAfPipeBK == 64: 8 chunks of 8 BF16s/row, or 16 chunks of 4 F32s/row).
  const std::uint32_t arow0 = kBf16In ? (tid >> 3U) : (tid >> 4U);
  const std::uint32_t acol8 = kBf16In ? (tid & 7U) : ((tid & 15U) >> 1U);
  const std::uint32_t acol_f32 = (tid & 15U) * 4U;
  const std::uint32_t sub4 = (tid & 1U) * 4U;

  // Consumer indices for XOR-swizzled A and B tiles.
  const std::uint32_t row_b_base = (wn * 32U) + g;
  const std::uint32_t b_swz = (g & 4U) << 2U;           // 0 for g=0..3, 16 for g=4..7 (4-bit)
  const std::uint32_t b_swz8 = ((g >> 1U) & 3U) << 4U;  // 16B chunk XOR swizzle (8-bit)
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_r7 = lane & 7U;
  const std::uint32_t lane_c8 = lane >> 4U;

  constexpr int kARowsBf16 = kBM / 32;
  constexpr int kARowsF32 = kBM / 16;

  for (; iter < iter_end; iter += iter_step) {
    std::uint32_t e = sparse_e;
    std::uint32_t m0 = iter;
    std::uint32_t end = sparse_end;
    if (use_tiles) {
      const uint4 td = __ldg(reinterpret_cast<const uint4*>(a.tile_descs + iter));
      e = td.x;
      if (e >= a.experts_count) continue;
      m0 = min(td.y, a.pairs);
      end = m0 + min(td.z, a.pairs - m0);
      if (m0 >= end) continue;
    }
    const Operand w = a.experts[e];
    if (w.k != a.w.k || w.rows != a.w.rows || w.bits != static_cast<std::uint8_t>(kBits)) continue;
    Operand w2{};
    if constexpr (kGlu) {
      w2 = a.experts2[e];
      if (w2.k != a.w2.k || w2.rows != a.w2.rows || w2.bits != static_cast<std::uint8_t>(kBits)) {
        continue;
      }
    }

    const std::uint32_t steps = w.k / kAfPipeBK;
    const bool grp32 = (w.group == 32U);
    const bool active_wm = (wm == 0U) || ((end - m0) > static_cast<std::uint32_t>(kBM / 2));
    const Operand bw = b_up ? w2 : w;
    const std::uint8_t* const b_row_start =
        bw.data + (static_cast<std::uint64_t>(b_row) * bw.row_bytes);
    const std::uint8_t* const b_data_base = b_row_start + (half * 16U);
    const std::uintptr_t bw_base = reinterpret_cast<std::uintptr_t>(bw.data);
    const std::uintptr_t bw_end = bw_base + (static_cast<std::uint64_t>(bw.rows) * bw.row_bytes);
    const bool bw_al8 = (bw_base & 7U) == 0U;
    const bool b_aligned16 = ((bw_base & 15U) == 0U) && ((bw.row_bytes & 15U) == 0U);
    const bool w_al8 = (reinterpret_cast<std::uintptr_t>(w.data) & 7U) == 0U;
    const std::uint32_t sh5_base0 =
        (kBits == 5 && w_al8)
            ? (((reinterpret_cast<std::uintptr_t>(w.data) >> 3U) ^ ((a.first + n0 + g) & steps)) &
               1U)
            : 0U;
    const bool w2_al8 = kGlu && ((reinterpret_cast<std::uintptr_t>(w2.data) & 7U) == 0U);
    const std::uint32_t sh5_base2 =
        (kBits == 5 && kGlu && w2_al8)
            ? (((reinterpret_cast<std::uintptr_t>(w2.data) >> 3U) ^ ((a.first2 + n0 + g) & steps)) &
               1U)
            : 0U;
    const std::uint8_t b_elem = bw.scale_type & kAffineScaleElement;
    const std::uint64_t b_scale_row =
        static_cast<std::uint64_t>(b_row) * static_cast<std::uint64_t>(bw.scale_row_bytes);
    const std::uint32_t b_elem_bytes = (b_elem == 3U) ? 4U : 2U;
    const std::uint8_t* const sb_ptr = (half == 0U) ? bw.scales : bw.biases;
    const bool sb_vec8 =
        kBf16Scale && (bw.group == 64U || bw.group == 32U) && ((bw.scale_row_bytes & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(bw.scales) & 15U) == 0U) &&
        (bw.biases == nullptr || ((reinterpret_cast<std::uintptr_t>(bw.biases) & 15U) == 0U));
    const float* xrow[kARowsF32];
    const __nv_bfloat16* xrow_bf16[kARowsBf16];
    if constexpr (kBf16In) {
      const auto* const x_base = static_cast<const __nv_bfloat16*>(a.x_bf16);
#pragma unroll
      for (int i = 0; i < kARowsBf16; ++i) {
        xrow_bf16[i] = nullptr;
        const std::uint32_t m = m0 + arow0 + (static_cast<std::uint32_t>(i) * 32U);
        if (m < end) {
          const std::int32_t pr = __ldg(a.pair_rows + m);
          if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
            xrow_bf16[i] = x_base + (static_cast<std::uint64_t>(pr) * a.x_stride);
          }
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < kARowsF32; ++i) {
        xrow[i] = nullptr;
        const std::uint32_t m = m0 + arow0 + (static_cast<std::uint32_t>(i) * 16U);
        if (m < end) {
          const std::int32_t pr = __ldg(a.pair_rows + m);
          if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
            xrow[i] = a.x + (static_cast<std::uint64_t>(pr) * a.x_stride);
          }
        }
      }
    }

    // Prologue L2 prefetch for L2-cold expert weights and scales/biases on longer K
    // (steps >= 16, e.g. K=2560; skipped on short K=640 where prologue stalls st=0 DMA).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (b_live && steps >= 16U) {
      const std::uint32_t pf_st0 = half * 2U;  // st=0 (half=0), st=2 (half=1)
      asm volatile("prefetch.global.L2 [%0];" : : "l"(b_row_start + (pf_st0 * kStageBytes)));
      asm volatile("prefetch.global.L2 [%0];" : : "l"(b_row_start + ((pf_st0 + 4U) * kStageBytes)));
      if constexpr (kBf16Scale) {
        if (sb_ptr != nullptr && sb_vec8) {
          asm volatile("prefetch.global.L2 [%0];" : : "l"(sb_ptr + b_scale_row));
          asm volatile("prefetch.global.L2 [%0];" : : "l"(sb_ptr + b_scale_row + 16U));
        }
      }
    }
#endif

    // half == 0 caches 8 BF16 scales; half == 1 caches 8 BF16 biases (4 regs/thread, 2x fewer
    // grp32 loads). Issued in issue_async and consumed in commit_sb after the current stage's MMAs.
    uint4 sb_cache = make_uint4(0U, 0U, 0U, 0U);

    auto issue_async = [&](std::uint32_t st, int stage) {
      const std::uint32_t k0 = st * kAfPipeBK;
      // 1. B raw kBits codes via cp.async.cg into smem (XOR-swizzled for 4/8-bit, flat 48B for
      // 5/6).
      std::uint8_t* const b_dst_row = bc_stage(stage) + (br * kCodeStride);
      if constexpr (kBits == 4) {
        std::uint8_t* const b_dst = b_dst_row + (swz_half * 16U);
        if (b_live) {
          const std::uint8_t* const b_src = b_data_base + (st * 32U);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          if (b_aligned16) {
            CpAsync16(b_dst, b_src);
          } else {
            const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b_src));
            const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
            *reinterpret_cast<uint2*>(b_dst) = lo;
            *reinterpret_cast<uint2*>(b_dst + 8U) = hi;
          }
#else
          const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b_src));
          const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
          *reinterpret_cast<uint2*>(b_dst) = lo;
          *reinterpret_cast<uint2*>(b_dst + 8U) = hi;
#endif
        } else {
          *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
        }
      } else if constexpr (kBits == 5) {
        if (b_live) {
          const std::uint8_t* const b_src = b_row_start + (static_cast<std::uint64_t>(st) * 40U);
          if (bw_al8) {
            const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(b_src);
            const std::uint32_t sh = static_cast<std::uint32_t>(addr & 8U);
            const std::uintptr_t aligned_addr = addr & ~std::uintptr_t{15U};
            const bool cp_ok = (aligned_addr >= bw_base) && ((aligned_addr + 48U) <= bw_end);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (cp_ok) {
              const auto* const aligned_src = reinterpret_cast<const std::uint8_t*>(aligned_addr);
              CpAsync16(b_dst_row + (half * 16U), aligned_src + (half * 16U));
              if (half == 0U) {
                CpAsync16(b_dst_row + 32U, aligned_src + 32U);
              }
            } else {
              if (half == 0U) {
                *reinterpret_cast<uint2*>(b_dst_row + sh) =
                    __ldg(reinterpret_cast<const uint2*>(b_src));
                *reinterpret_cast<uint2*>(b_dst_row + sh + 16U) =
                    __ldg(reinterpret_cast<const uint2*>(b_src + 16U));
                *reinterpret_cast<uint2*>(b_dst_row + sh + 32U) =
                    __ldg(reinterpret_cast<const uint2*>(b_src + 32U));
              } else {
                *reinterpret_cast<uint2*>(b_dst_row + sh + 8U) =
                    __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
                *reinterpret_cast<uint2*>(b_dst_row + sh + 24U) =
                    __ldg(reinterpret_cast<const uint2*>(b_src + 24U));
              }
            }
#else
            (void)cp_ok;
            if (half == 0U) {
              *reinterpret_cast<uint2*>(b_dst_row + sh) =
                  __ldg(reinterpret_cast<const uint2*>(b_src));
              *reinterpret_cast<uint2*>(b_dst_row + sh + 16U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 16U));
              *reinterpret_cast<uint2*>(b_dst_row + sh + 32U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 32U));
            } else {
              *reinterpret_cast<uint2*>(b_dst_row + sh + 8U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
              *reinterpret_cast<uint2*>(b_dst_row + sh + 24U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 24U));
            }
#endif
          } else {
            const auto* const s16 = reinterpret_cast<const std::uint16_t*>(b_src);
            auto* const d16 = reinterpret_cast<std::uint16_t*>(b_dst_row);
#pragma unroll
            for (std::uint32_t j = 0U; j < 10U; ++j) {
              d16[(half * 10U) + j] = __ldg(s16 + (half * 10U) + j);
            }
          }
        } else {
          *reinterpret_cast<uint4*>(b_dst_row + (half * 16U)) = make_uint4(0U, 0U, 0U, 0U);
          if (half == 0U) {
            *reinterpret_cast<uint4*>(b_dst_row + 32U) = make_uint4(0U, 0U, 0U, 0U);
          }
        }
      } else if constexpr (kBits == 6) {
        if (b_live) {
          const std::uint8_t* const b_src = b_row_start + (static_cast<std::uint64_t>(st) * 48U);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          if (b_aligned16) {
            CpAsync16(b_dst_row + (half * 16U), b_src + (half * 16U));
            if (half == 0U) {
              CpAsync16(b_dst_row + 32U, b_src + 32U);
            }
          } else if (bw_al8) {
            if (half == 0U) {
              *reinterpret_cast<uint2*>(b_dst_row) = __ldg(reinterpret_cast<const uint2*>(b_src));
              *reinterpret_cast<uint2*>(b_dst_row + 8U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
              *reinterpret_cast<uint2*>(b_dst_row + 32U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 32U));
              *reinterpret_cast<uint2*>(b_dst_row + 40U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 40U));
            } else {
              *reinterpret_cast<uint2*>(b_dst_row + 16U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 16U));
              *reinterpret_cast<uint2*>(b_dst_row + 24U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 24U));
            }
          } else {
            const auto* const s16 = reinterpret_cast<const std::uint16_t*>(b_src);
            auto* const d16 = reinterpret_cast<std::uint16_t*>(b_dst_row);
#pragma unroll
            for (std::uint32_t j = 0U; j < 12U; ++j) {
              d16[(half * 12U) + j] = __ldg(s16 + (half * 12U) + j);
            }
          }
#else
          const auto* const s16 = reinterpret_cast<const std::uint16_t*>(b_src);
          auto* const d16 = reinterpret_cast<std::uint16_t*>(b_dst_row);
#pragma unroll
          for (std::uint32_t j = 0U; j < 12U; ++j) {
            d16[(half * 12U) + j] = __ldg(s16 + (half * 12U) + j);
          }
#endif
        } else {
          *reinterpret_cast<uint4*>(b_dst_row + (half * 16U)) = make_uint4(0U, 0U, 0U, 0U);
          if (half == 0U) {
            *reinterpret_cast<uint4*>(b_dst_row + 32U) = make_uint4(0U, 0U, 0U, 0U);
          }
        }
      } else {  // kBits == 8
        const std::uint32_t swz_a = half ^ swz8;
        const std::uint32_t swz_b = (half + 2U) ^ swz8;
        if (b_live) {
          const std::uint8_t* const b_src = b_row_start + (static_cast<std::uint64_t>(st) * 64U);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          if (b_aligned16) {
            CpAsync16(b_dst_row + (swz_a * 16U), b_src + (half * 16U));
            CpAsync16(b_dst_row + (swz_b * 16U), b_src + ((half + 2U) * 16U));
          } else {
            const std::uint8_t* const src_a = b_src + (half * 16U);
            const std::uint8_t* const src_b = b_src + ((half + 2U) * 16U);
            *reinterpret_cast<uint2*>(b_dst_row + (swz_a * 16U)) =
                __ldg(reinterpret_cast<const uint2*>(src_a));
            *reinterpret_cast<uint2*>(b_dst_row + (swz_a * 16U) + 8U) =
                __ldg(reinterpret_cast<const uint2*>(src_a + 8U));
            *reinterpret_cast<uint2*>(b_dst_row + (swz_b * 16U)) =
                __ldg(reinterpret_cast<const uint2*>(src_b));
            *reinterpret_cast<uint2*>(b_dst_row + (swz_b * 16U) + 8U) =
                __ldg(reinterpret_cast<const uint2*>(src_b + 8U));
          }
#else
          const std::uint8_t* const src_a = b_src + (half * 16U);
          const std::uint8_t* const src_b = b_src + ((half + 2U) * 16U);
          *reinterpret_cast<uint2*>(b_dst_row + (swz_a * 16U)) =
              __ldg(reinterpret_cast<const uint2*>(src_a));
          *reinterpret_cast<uint2*>(b_dst_row + (swz_a * 16U) + 8U) =
              __ldg(reinterpret_cast<const uint2*>(src_a + 8U));
          *reinterpret_cast<uint2*>(b_dst_row + (swz_b * 16U)) =
              __ldg(reinterpret_cast<const uint2*>(src_b));
          *reinterpret_cast<uint2*>(b_dst_row + (swz_b * 16U) + 8U) =
              __ldg(reinterpret_cast<const uint2*>(src_b + 8U));
#endif
        } else {
          *reinterpret_cast<uint4*>(b_dst_row + (swz_a * 16U)) = make_uint4(0U, 0U, 0U, 0U);
          *reinterpret_cast<uint4*>(b_dst_row + (swz_b * 16U)) = make_uint4(0U, 0U, 0U, 0U);
        }
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      // Zero-register L2 prefetch for L2-cold expert weights:
      // 8 K-steps ahead on long K, 4 K-steps ahead on short K.
      if (b_live && half == 0U) {
        if (steps >= 16U) {
          if (((st & 3U) == 0U) && (st + 8U) < steps) {
            asm volatile("prefetch.global.L2 [%0];"
                         :
                         : "l"(b_row_start + (static_cast<std::uint64_t>(st + 8U) * kStageBytes)));
          }
        } else if ((st + 4U) < steps) {
          asm volatile("prefetch.global.L2 [%0];"
                       :
                       : "l"(b_row_start + (static_cast<std::uint64_t>(st + 4U) * kStageBytes)));
        }
      }
#endif
      // 2. A tile into XOR-swizzled smem.
      __nv_bfloat16* const a_stage = as_stage(stage);
      if constexpr (kBf16In) {
#pragma unroll
        for (int i = 0; i < kARowsBf16; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          __nv_bfloat16* const a_dst = a_stage + (r * kAfPipeBK) + (s_c8 * 8U);
          if (xrow_bf16[i] != nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            CpAsync16(a_dst, xrow_bf16[i] + k0 + (acol8 * 8U));
            if (acol8 == 0U && (st + 2U) < steps) {
              asm volatile("prefetch.global.L2 [%0];"
                           :
                           : "l"(xrow_bf16[i] + k0 + (2U * kAfPipeBK)));
            }
#else
            *reinterpret_cast<uint4*>(a_dst) =
                __ldg(reinterpret_cast<const uint4*>(xrow_bf16[i] + k0 + (acol8 * 8U)));
#endif
          } else {
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < kARowsF32; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 16U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          __nv_bfloat16* const a_dst = a_stage + (r * kAfPipeBK) + (s_c8 * 8U) + sub4;
          const float4 v = (xrow[i] != nullptr)
                               ? __ldg(reinterpret_cast<const float4*>(xrow[i] + k0 + acol_f32))
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          *reinterpret_cast<uint2*>(a_dst) = make_uint2(decode::PackPair<__nv_bfloat16>(v.x, v.y),
                                                        decode::PackPair<__nv_bfloat16>(v.z, v.w));
        }
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      CpAsyncCommit();
#endif
      // 3. Issue non-blocking 8-group scale/bias uint4 load (overlaps with current stage's MMAs).
      if constexpr (kBf16Scale) {
        if (b_live && sb_ptr != nullptr) {
          const bool vec8_ok =
              sb_vec8 && (grp32 ? (((st & ~3U) + 4U) <= steps) : (((st & ~7U) + 8U) <= steps));
          if (vec8_ok) {
            const std::uint32_t reload = grp32 ? (st & 3U) : (st & 7U);
            if (reload == 0U) {
              const std::uint64_t at =
                  b_scale_row + (static_cast<std::uint64_t>(grp32 ? (st * 2U) : st) * 2U);
              sb_cache = __ldg(reinterpret_cast<const uint4*>(sb_ptr + at));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
              if (st + (grp32 ? 8U : 16U) <= steps) {
                asm volatile("prefetch.global.L2 [%0];" : : "l"(sb_ptr + at + 16U));
              }
#endif
            }
          }
        }
      }
    };

    auto commit_sb = [&](std::uint32_t st, int stage) {
      const std::uint32_t k0 = st * kAfPipeBK;
      uint2* const sb_dst = sb_stage(stage);
      if constexpr (kBf16Scale) {
        std::uint32_t packed = 0U;
        if (b_live && sb_ptr != nullptr) {
          const bool vec8_ok =
              sb_vec8 && (grp32 ? (((st & ~3U) + 4U) <= steps) : (((st & ~7U) + 8U) <= steps));
          if (vec8_ok) {
            if (grp32) {
              const std::uint32_t widx = st & 3U;
              packed = (widx == 0U)   ? sb_cache.x
                       : (widx == 1U) ? sb_cache.y
                       : (widx == 2U) ? sb_cache.z
                                      : sb_cache.w;
            } else {
              const std::uint32_t idx = st & 7U;
              const std::uint32_t widx = idx >> 1U;
              const std::uint32_t sw = (widx == 0U)   ? sb_cache.x
                                       : (widx == 1U) ? sb_cache.y
                                       : (widx == 2U) ? sb_cache.z
                                                      : sb_cache.w;
              packed = SplatBf16Half(sw, (idx & 1U) != 0U);
            }
          } else {
            if (grp32) {
              const std::uint32_t g0 = k0 / 32U;
              const std::uint64_t at0 = b_scale_row + (static_cast<std::uint64_t>(g0) * 2U);
              const std::uint32_t v0 = AffineScalarBits(sb_ptr + at0, 2U);
              const std::uint32_t v1 = AffineScalarBits(sb_ptr + at0 + 2U, 2U);
              packed = v0 | (v1 << 16U);
            } else {
              const std::uint32_t grp = k0 / bw.group;
              const std::uint64_t at = b_scale_row + (static_cast<std::uint64_t>(grp) * 2U);
              const std::uint32_t v0 = AffineScalarBits(sb_ptr + at, 2U);
              packed = v0 | (v0 << 16U);
            }
          }
        }
        reinterpret_cast<std::uint32_t*>(sb_dst)[(br * 2U) + half] = packed;
      } else {
        if (grp32 || half == 0U) {
          if (b_live) {
            const std::uint32_t grp = (k0 + (half * 32U)) / bw.group;
            const std::uint64_t at = b_scale_row + (static_cast<std::uint64_t>(grp) * b_elem_bytes);
            const float sv = AffineScalar(AffineScalarBits(bw.scales + at, b_elem), b_elem);
            const float bv = (bw.biases != nullptr)
                                 ? AffineScalar(AffineScalarBits(bw.biases + at, b_elem), b_elem)
                                 : 0.0f;
            sb_dst[(br * 2U) + half] = make_uint2(__float_as_uint(sv), __float_as_uint(bv));
          } else {
            sb_dst[(br * 2U) + half] = make_uint2(0U, 0U);
          }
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

    // Prologue: prime kStages - 1 stages in flight.
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
      if (static_cast<std::uint32_t>(s) < steps) {
        issue_async(static_cast<std::uint32_t>(s), s);
        commit_sb(static_cast<std::uint32_t>(s), s);
      } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        CpAsyncCommit();
#endif
      }
    }

    for (std::uint32_t st = 0; st < steps; ++st) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      CpAsyncWait<kStages - 2>();
#endif
      __syncthreads();
      const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
      const int nxt_stage = static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages));
      if (nxt_st < steps) {
        issue_async(nxt_st, nxt_stage);
      } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        CpAsyncCommit();
#endif
      }

      if (active_wm) {
        const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
        const __nv_bfloat16* const a_cur = as_stage(cur);
        const std::uint8_t* const bc_cur = bc_stage(cur);
        const uint2* const sb_cur = sb_stage(cur);

        uint2 sb_raw[kNt];
        uint2 sb[kNt];
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          if constexpr (kBf16Scale) {
            sb_raw[nt] = sb_cur[row_b_base + (static_cast<std::uint32_t>(nt) * 8U)];
            sb[nt] = grp32 ? make_uint2(SplatBf16Half(sb_raw[nt].x, false),
                                        SplatBf16Half(sb_raw[nt].y, false))
                           : sb_raw[nt];
          } else {
            sb[nt] = sb_cur[(row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * 2U];
          }
        }

        std::uint32_t af[2][4];
        {
          const std::uint32_t s_c8_0 = lane_c8 ^ lane_r7;
          LdMatrix4(af[0], a_cur + (a_row_base * kAfPipeBK) + (s_c8_0 * 8U));
        }

#pragma unroll
        for (int kk = 0; kk < kAfPipeBK; kk += 16) {
          if (grp32 && kk == 32) {
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              if constexpr (kBf16Scale) {
                sb[nt] = make_uint2(SplatBf16Half(sb_raw[nt].x, true),
                                    SplatBf16Half(sb_raw[nt].y, true));
              } else {
                sb[nt] = sb_cur[((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * 2U) + 1U];
              }
            }
          }
          const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
          const std::uint32_t s_c8_nxt =
              ((static_cast<std::uint32_t>(kk + 16) >> 3U) + lane_c8) ^ lane_r7;
          std::uint32_t b0[kNt];
          std::uint32_t b1[kNt];
          if constexpr (kBits == 4) {
            const std::uint32_t boff = ((static_cast<std::uint32_t>(kk) >> 1U) + q) ^ b_swz;
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              const std::uint32_t bidx =
                  ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kCodeStride) + boff;
              const std::uint32_t p0 = bc_cur[bidx];
              const std::uint32_t p1 = bc_cur[bidx + 4U];
              if constexpr (kBf16Scale) {
                b0[nt] = AffineDecodePairBf16(p0, sb[nt].x, sb[nt].y);
                b1[nt] = AffineDecodePairBf16(p1, sb[nt].x, sb[nt].y);
              } else {
                const float sx = __uint_as_float(sb[nt].x);
                const float sy = __uint_as_float(sb[nt].y);
                b0[nt] =
                    decode::PackPair<__nv_bfloat16>(fmaf(sx, static_cast<float>(p0 & 15U), sy),
                                                    fmaf(sx, static_cast<float>(p0 >> 4U), sy));
                b1[nt] =
                    decode::PackPair<__nv_bfloat16>(fmaf(sx, static_cast<float>(p1 & 15U), sy),
                                                    fmaf(sx, static_cast<float>(p1 >> 4U), sy));
              }
            }
          } else if constexpr (kBits == 5) {
            const std::uint32_t boff5 = ((static_cast<std::uint32_t>(kk) >> 4U) * 10U) + q;
            const std::uint32_t shift5 = q * 2U;
            const std::uint32_t sh5_0 = w_al8 ? ((sh5_base0 ^ (st & 1U)) << 3U) : 0U;
            const std::uint32_t sh5_2 = (kGlu && w2_al8) ? ((sh5_base2 ^ (st & 1U)) << 3U) : 0U;
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              const std::uint32_t sh = (kGlu && nt >= 2) ? sh5_2 : sh5_0;
              const std::uint32_t bidx =
                  ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kCodeStride) + sh + boff5;
              const std::uint32_t r0 = (static_cast<std::uint32_t>(bc_cur[bidx]) |
                                        (static_cast<std::uint32_t>(bc_cur[bidx + 1U]) << 8U)) >>
                                       shift5;
              const std::uint32_t r1 = (static_cast<std::uint32_t>(bc_cur[bidx + 5U]) |
                                        (static_cast<std::uint32_t>(bc_cur[bidx + 6U]) << 8U)) >>
                                       shift5;
              const std::uint32_t q0_lo = r0 & 31U;
              const std::uint32_t q0_hi = (r0 >> 5U) & 31U;
              const std::uint32_t q1_lo = r1 & 31U;
              const std::uint32_t q1_hi = (r1 >> 5U) & 31U;
              if constexpr (kBf16Scale) {
                b0[nt] = AffineDecodePairBf16Codes(q0_lo, q0_hi, sb[nt].x, sb[nt].y);
                b1[nt] = AffineDecodePairBf16Codes(q1_lo, q1_hi, sb[nt].x, sb[nt].y);
              } else {
                const float sx = __uint_as_float(sb[nt].x);
                const float sy = __uint_as_float(sb[nt].y);
                b0[nt] = decode::PackPair<__nv_bfloat16>(fmaf(sx, static_cast<float>(q0_lo), sy),
                                                         fmaf(sx, static_cast<float>(q0_hi), sy));
                b1[nt] = decode::PackPair<__nv_bfloat16>(fmaf(sx, static_cast<float>(q1_lo), sy),
                                                         fmaf(sx, static_cast<float>(q1_hi), sy));
              }
            }
          } else if constexpr (kBits == 6) {
            const std::uint32_t boff6 =
                ((static_cast<std::uint32_t>(kk) >> 4U) * 12U) + ((q * 3U) >> 1U);
            const std::uint32_t shift6 = (q & 1U) * 4U;
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              const std::uint32_t bidx =
                  ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kCodeStride) + boff6;
              const std::uint32_t r0 = (static_cast<std::uint32_t>(bc_cur[bidx]) |
                                        (static_cast<std::uint32_t>(bc_cur[bidx + 1U]) << 8U)) >>
                                       shift6;
              const std::uint32_t r1 = (static_cast<std::uint32_t>(bc_cur[bidx + 6U]) |
                                        (static_cast<std::uint32_t>(bc_cur[bidx + 7U]) << 8U)) >>
                                       shift6;
              const std::uint32_t q0_lo = r0 & 63U;
              const std::uint32_t q0_hi = (r0 >> 6U) & 63U;
              const std::uint32_t q1_lo = r1 & 63U;
              const std::uint32_t q1_hi = (r1 >> 6U) & 63U;
              if constexpr (kBf16Scale) {
                b0[nt] = AffineDecodePairBf16Codes(q0_lo, q0_hi, sb[nt].x, sb[nt].y);
                b1[nt] = AffineDecodePairBf16Codes(q1_lo, q1_hi, sb[nt].x, sb[nt].y);
              } else {
                const float sx = __uint_as_float(sb[nt].x);
                const float sy = __uint_as_float(sb[nt].y);
                b0[nt] = decode::PackPair<__nv_bfloat16>(fmaf(sx, static_cast<float>(q0_lo), sy),
                                                         fmaf(sx, static_cast<float>(q0_hi), sy));
                b1[nt] = decode::PackPair<__nv_bfloat16>(fmaf(sx, static_cast<float>(q1_lo), sy),
                                                         fmaf(sx, static_cast<float>(q1_hi), sy));
              }
            }
          } else {  // kBits == 8: exact F32 decode + PackBf16PairF32 (128+q drops LSBs in BF16!)
            const std::uint32_t boff8 = (static_cast<std::uint32_t>(kk) + (q * 2U)) ^ b_swz8;
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              const std::uint32_t bidx =
                  ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kCodeStride) + boff8;
              const std::uint32_t p0 = *reinterpret_cast<const std::uint16_t*>(bc_cur + bidx);
              const std::uint32_t p1 = *reinterpret_cast<const std::uint16_t*>(bc_cur + bidx + 8U);
              const float sx =
                  kBf16Scale ? __uint_as_float(sb[nt].x << 16U) : __uint_as_float(sb[nt].x);
              const float sy =
                  kBf16Scale ? __uint_as_float(sb[nt].y << 16U) : __uint_as_float(sb[nt].y);
              b0[nt] = PackBf16PairF32(fmaf(sx, static_cast<float>(p0 & 0xFFU), sy),
                                       fmaf(sx, static_cast<float>(p0 >> 8U), sy));
              b1[nt] = PackBf16PairF32(fmaf(sx, static_cast<float>(p1 & 0xFFU), sy),
                                       fmaf(sx, static_cast<float>(p1 >> 8U), sy));
            }
          }
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            if (mt + 1 < kMt) {
              LdMatrix4(
                  af[(mt + 1) & 1],
                  a_cur + ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kAfPipeBK) +
                      (s_c8 * 8U));
            } else if (kk + 16 < kAfPipeBK) {
              LdMatrix4(af[(mt + 1) & 1], a_cur + (a_row_base * kAfPipeBK) + (s_c8_nxt * 8U));
            }
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              Mma<__nv_bfloat16>(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
            }
          }
        }
      }

      if (nxt_st < steps) {
        commit_sb(nxt_st, nxt_stage);
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    CpAsyncWait<0>();
#endif
    __syncthreads();

    if constexpr (kCombine) {
      // Stage kBM/2 rows x 128 F32 outputs at a time through the K-loop's SMEM
      // (16.5 KiB for BM=64, 33.0 KiB for BM=128; fits inside every stage config)
      // so all 32 lanes of each warp issue 100%-coalesced 128 B REDG.E.ADD.F32
      // reductions directly into F32 a.y (pre-initialized with shared expert or 0).
      // Full 23-bit F32 accumulation eliminates the 7-bit BF16 atomicAdd rounding
      // drift across 10 experts x 48 layers.
      constexpr std::uint32_t kHalfM = static_cast<std::uint32_t>(kBM / 2);
      constexpr std::uint32_t kStageCols = kAfPipeBN + 4U;  // 132 floats (bank-conflict-free)
      static_assert(kHalfM * kStageCols * sizeof(float) <=
                    AffineGroupedPipeSharedBytes<kBM, kStages, kBf16Scale, kBits>());
      auto* const smem_f32 = reinterpret_cast<float*>(grouped_smem);
      auto row_weight = [&](std::uint32_t r) -> float {
        const std::uint32_t m = m0 + r;
        if (m >= end) return 0.0f;
        std::uint32_t slot = m;
        if (a.pair_out != nullptr) {
          const std::int32_t po = __ldg(a.pair_out + m);
          if (po < 0) return 0.0f;
          slot = static_cast<std::uint32_t>(po);
        }
        return (a.combine_weights != nullptr) ? __ldg(a.combine_weights + slot) : 1.0f;
      };
      const std::uint32_t n_halves = ((end - m0) > kHalfM) ? 2U : 1U;
      for (std::uint32_t half_m = 0U; half_m < n_halves; ++half_m) {
        if (wm == half_m) {
          const std::uint32_t r_base = half_m * kHalfM;
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t sm_r0 = (static_cast<std::uint32_t>(mt) * 16U) + g;
            const std::uint32_t sm_r1 = sm_r0 + 8U;
            const float w0 = row_weight(r_base + sm_r0);
            const float w1 = row_weight(r_base + sm_r1);
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              const std::uint32_t col =
                  (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
              const std::uint32_t n = n0 + col;
              const float s0 = (n < a.outputs) ? RowScale(w, a.first + n) : 0.0f;
              const float s1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 0.0f;
              smem_f32[(sm_r0 * kStageCols) + col] = c[mt][nt][0] * s0 * w0;
              smem_f32[(sm_r0 * kStageCols) + col + 1U] = c[mt][nt][1] * s1 * w0;
              smem_f32[(sm_r1 * kStageCols) + col] = c[mt][nt][2] * s0 * w1;
              smem_f32[(sm_r1 * kStageCols) + col + 1U] = c[mt][nt][3] * s1 * w1;
            }
          }
        }
        __syncthreads();
        // 8 warps drain all kHalfM staged rows (kHalfM / 8 rows/warp), 4 passes of
        // 32 lanes x 4 B = 128 B coalesced F32 reductions per row.
        constexpr std::uint32_t kRowsPerWarp = kHalfM / 8U;
        for (std::uint32_t dr = 0U; dr < kRowsPerWarp; ++dr) {
          const std::uint32_t sm_r = (warp_id * kRowsPerWarp) + dr;
          const std::uint32_t m = m0 + (half_m * kHalfM) + sm_r;
          if (m >= end) continue;
          std::uint32_t slot = m;
          if (a.pair_out != nullptr) {
            const std::int32_t po = __ldg(a.pair_out + m);
            if (po < 0) continue;
            slot = static_cast<std::uint32_t>(po);
          }
          const std::uint32_t tok = slot / a.combine_used;
          if (tok >= a.y_rows) continue;
          float* const row_dst = a.y + (static_cast<std::uint64_t>(tok) * a.y_stride) + n0;
          const float* const row_sm = smem_f32 + (sm_r * kStageCols);
#pragma unroll
          for (std::uint32_t qn = 0U; qn < 4U; ++qn) {
            const std::uint32_t col = (qn * 32U) + lane;
            if (n0 + col < a.outputs) {
              RedAddF32(row_dst + col, row_sm[col]);
            }
          }
        }
        __syncthreads();
      }
      continue;
    }

    // Coalesced SMEM-staged BF16 epilogue: turns 16 B half-sector scattered stores
    // into 128 B (GLU) / 256 B (plain) full-cacheline streaming stores per row.
    if constexpr (kBf16Out) {
      constexpr std::uint32_t kOutCols =
          static_cast<std::uint32_t>(kGlu ? (kAfPipeBN / 2) : kAfPipeBN);
      constexpr std::uint32_t kSmCols = kOutCols + 8U;  // +16 B bank-conflict-free padding
      static_assert(static_cast<std::uint32_t>(kBM) * kSmCols * sizeof(__nv_bfloat16) <=
                    AffineGroupedPipeSharedBytes<kBM, kStages, kBf16Scale, kBits>());
      auto* const smem_bf16 = reinterpret_cast<__nv_bfloat16*>(grouped_smem);
      const std::uint32_t wm_off = wm * static_cast<std::uint32_t>(kBM / 2);
      const std::uint32_t tile_rows = min(end - m0, static_cast<std::uint32_t>(kBM));
      if (active_wm) {
        if constexpr (kGlu) {
#pragma unroll
          for (int nt = 0; nt < kNt / 2; ++nt) {
            const std::uint32_t col = (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
            const std::uint32_t n = n0 + col;
            const float rs_g0 = (n < a.outputs) ? RowScale(w, a.first + n) : 1.0f;
            const float rs_g1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 1.0f;
            const float rs_u0 = (n < a.outputs) ? RowScale(w2, a.first2 + n) : 1.0f;
            const float rs_u1 = (n + 1U < a.outputs) ? RowScale(w2, a.first2 + n + 1U) : 1.0f;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
              const std::uint32_t r0 = wm_off + (static_cast<std::uint32_t>(mt) * 16U) + g;
              const auto& cg = c[mt][nt];
              const auto& cu = c[mt][nt + (kNt / 2)];
              *reinterpret_cast<std::uint32_t*>(smem_bf16 + (r0 * kSmCols) + col) =
                  PackBf16PairF32(GgmlFastSwiGlu(cg[0] * rs_g0, cu[0] * rs_u0),
                                  GgmlFastSwiGlu(cg[1] * rs_g1, cu[1] * rs_u1));
              *reinterpret_cast<std::uint32_t*>(smem_bf16 + ((r0 + 8U) * kSmCols) + col) =
                  PackBf16PairF32(GgmlFastSwiGlu(cg[2] * rs_g0, cu[2] * rs_u0),
                                  GgmlFastSwiGlu(cg[3] * rs_g1, cu[3] * rs_u1));
            }
          }
        } else {
#pragma unroll
          for (int nt = 0; nt < kNt; ++nt) {
            const std::uint32_t col = (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
            const std::uint32_t n = n0 + col;
            const float rs0 = (n < a.outputs) ? RowScale(w, a.first + n) : 1.0f;
            const float rs1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 1.0f;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
              const std::uint32_t r0 = wm_off + (static_cast<std::uint32_t>(mt) * 16U) + g;
              *reinterpret_cast<std::uint32_t*>(smem_bf16 + (r0 * kSmCols) + col) =
                  PackBf16PairF32(c[mt][nt][0] * rs0, c[mt][nt][1] * rs1);
              *reinterpret_cast<std::uint32_t*>(smem_bf16 + ((r0 + 8U) * kSmCols) + col) =
                  PackBf16PairF32(c[mt][nt][2] * rs0, c[mt][nt][3] * rs1);
            }
          }
        }
      }
      __syncthreads();
      const bool full_n = (n0 + kOutCols) <= a.outputs;
      const bool stream_out = a.y_rows >= 512U;
      auto* const y_bf16_base = static_cast<__nv_bfloat16*>(a.y_bf16);
      for (std::uint32_t r = warp_id; r < tile_rows; r += 8U) {
        const std::uint32_t m = m0 + r;
        std::uint32_t out = m;
        if (a.pair_out != nullptr) {
          const std::int32_t po = __ldg(a.pair_out + m);
          if (po < 0) continue;
          out = static_cast<std::uint32_t>(po);
        }
        if (out >= a.y_rows) continue;
        __nv_bfloat16* const row_dst =
            y_bf16_base + (static_cast<std::uint64_t>(out) * a.y_stride) + n0;
        const __nv_bfloat16* const row_sm = smem_bf16 + (r * kSmCols);
        if constexpr (kGlu) {
          const std::uint32_t col = lane * 2U;
          if (full_n && ((reinterpret_cast<std::uintptr_t>(row_dst) & 3U) == 0U)) {
            const std::uint32_t v = *reinterpret_cast<const std::uint32_t*>(row_sm + col);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (stream_out) {
              __stcs(reinterpret_cast<std::uint32_t*>(row_dst + col), v);
            } else {
              *reinterpret_cast<std::uint32_t*>(row_dst + col) = v;
            }
#else
            *reinterpret_cast<std::uint32_t*>(row_dst + col) = v;
#endif
          } else {
            if (n0 + col < a.outputs) row_dst[col] = row_sm[col];
            if (n0 + col + 1U < a.outputs) row_dst[col + 1U] = row_sm[col + 1U];
          }
        } else {
          const std::uint32_t col = lane * 4U;
          if (full_n && ((reinterpret_cast<std::uintptr_t>(row_dst) & 7U) == 0U)) {
            const uint2 v = *reinterpret_cast<const uint2*>(row_sm + col);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (stream_out) {
              __stcs(reinterpret_cast<uint2*>(row_dst + col), v);
            } else {
              *reinterpret_cast<uint2*>(row_dst + col) = v;
            }
#else
            *reinterpret_cast<uint2*>(row_dst + col) = v;
#endif
          } else {
#pragma unroll
            for (std::uint32_t j = 0U; j < 4U; ++j) {
              if (n0 + col + j < a.outputs) row_dst[col + j] = row_sm[col + j];
            }
          }
        }
      }
      __syncthreads();
      continue;
    }

    if (!active_wm) continue;

    // Epilogue: hoist pair_out lookup per row and write packed pairs where aligned.
    auto out_row = [&](std::uint32_t r) -> std::int64_t {
      const std::uint32_t m = m0 + r;
      if (m >= end) return -1;
      std::uint32_t out = m;
      if (a.pair_out != nullptr) {
        const std::int32_t po = __ldg(a.pair_out + m);
        if (po < 0) return -1;
        out = static_cast<std::uint32_t>(po);
      }
      return (out < a.y_rows) ? static_cast<std::int64_t>(out) : -1;
    };
    auto store_pair = [&](std::int64_t out, std::uint32_t col, float v0, float v1) {
      if (out < 0) return;
      const std::uint32_t n = n0 + col;
      if (n >= a.outputs) return;
      if constexpr (kBf16Out) {
        __nv_bfloat16* const dst = static_cast<__nv_bfloat16*>(a.y_bf16) +
                                   (static_cast<std::uint64_t>(out) * a.y_stride) + n;
        if ((n + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U)) {
          *reinterpret_cast<std::uint32_t*>(dst) = PackBf16PairF32(v0, v1);
        } else {
          dst[0] = FromFloat<__nv_bfloat16>(v0);
          if (n + 1U < a.outputs) dst[1] = FromFloat<__nv_bfloat16>(v1);
        }
      } else {
        float* const dst = a.y + (static_cast<std::uint64_t>(out) * a.y_stride) + n;
        if ((n + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          if (a.y_rows >= 512U) {
            __stcs(reinterpret_cast<float2*>(dst), make_float2(v0, v1));
          } else {
            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
          }
#else
          *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
#endif
        } else {
          dst[0] = v0;
          if (n + 1U < a.outputs) dst[1] = v1;
        }
      }
    };

    std::int64_t out_r0[kMt];
    std::int64_t out_r1[kMt];
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t r =
          (wm * static_cast<std::uint32_t>(kBM / 2)) + (static_cast<std::uint32_t>(mt) * 16U) + g;
      out_r0[mt] = out_row(r);
      out_r1[mt] = out_row(r + 8U);
    }

    if constexpr (kGlu) {
#pragma unroll
      for (int nt = 0; nt < kNt / 2; ++nt) {
        const std::uint32_t col = (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        const std::uint32_t n = n0 + col;
        const float rs_g0 = (n < a.outputs) ? RowScale(w, a.first + n) : 1.0f;
        const float rs_g1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 1.0f;
        const float rs_u0 = (n < a.outputs) ? RowScale(w2, a.first2 + n) : 1.0f;
        const float rs_u1 = (n + 1U < a.outputs) ? RowScale(w2, a.first2 + n + 1U) : 1.0f;
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          const auto& cg = c[mt][nt];
          const auto& cu = c[mt][nt + (kNt / 2)];
          store_pair(out_r0[mt], col, GgmlFastSwiGlu(cg[0] * rs_g0, cu[0] * rs_u0),
                     GgmlFastSwiGlu(cg[1] * rs_g1, cu[1] * rs_u1));
          store_pair(out_r1[mt], col, GgmlFastSwiGlu(cg[2] * rs_g0, cu[2] * rs_u0),
                     GgmlFastSwiGlu(cg[3] * rs_g1, cu[3] * rs_u1));
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t col = (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        const std::uint32_t n = n0 + col;
        const float rs0 = (n < a.outputs) ? RowScale(w, a.first + n) : 1.0f;
        const float rs1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 1.0f;
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          store_pair(out_r0[mt], col, c[mt][nt][0] * rs0, c[mt][nt][1] * rs1);
          store_pair(out_r1[mt], col, c[mt][nt][2] * rs0, c[mt][nt][3] * rs1);
        }
      }
    }
  }
}

// Q35-MLX-PF4 / F12-MLX-SPEED: 4-bit bias-mode BF16 affine dense prefill MMA kernel.
// 256x128x64 STAGES=2 (128x32/warp, 74 KiB smem, MT=8/NT=4, double-buffered af[2][4])
// for large M (rows >= 512) and 128x128x64 STAGES=4 (64x32/warp, 84 KiB smem) for
// smaller M, with conflict-free XOR-swizzled A and B codes, overlapped half-split
// uint4 scale/bias cache, cross-kk LdMatrix4 pipelining, direct-to-MMA HFMA2/F32
// decode, and L2-sized M-group swizzle.
inline constexpr int kAfDenseBM = 128;
inline constexpr int kAfDenseBMWide = 256;
inline constexpr int kAfDenseBN = 128;
inline constexpr int kAfDenseBK = 64;
inline constexpr int kAfDenseThreads = 256;
inline constexpr int kAfDenseCodeStride = 32;

template <int kBM, int kBN, int kStages, bool kBf16Scale = true>
constexpr std::uint32_t AffineDensePipeSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kAfDenseBK * sizeof(__nv_bfloat16)) +
                                    (kStages * kBN * kAfDenseCodeStride) +
                                    (kStages * kBN * (kBf16Scale ? 1 : 2) * sizeof(uint2)));
}

template <int kBM, int kBN, int kStages, bool kBf16In, bool kBf16Scale, bool kBf16Out,
          bool kGlu = false, bool kZeroPoint = false>
__global__ void __launch_bounds__(kAfDenseThreads, (kBM == 128 && kStages == 2) ? 2 : 1)
    AffineDensePipeKernel(const Args a, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kMt = (kBM / 2) / 16;  // 8 (128 rows/warp) or 4 (64 rows/warp)
  constexpr int kNt = (kBN / 4) / 8;   // 4 (32 cols/warp)
  constexpr int kSbRowStride = kBf16Scale ? 1 : 2;
  extern __shared__ __align__(16) std::uint8_t dense_smem[];
  auto* const as_base = reinterpret_cast<__nv_bfloat16*>(dense_smem);
  std::uint8_t* const b_codes_base =
      dense_smem + (kStages * kBM * kAfDenseBK * sizeof(__nv_bfloat16));
  auto* const b_sb_base =
      reinterpret_cast<uint2*>(b_codes_base + (kStages * kBN * kAfDenseCodeStride));
  const auto as_stage = [&](int stage) -> __nv_bfloat16* {
    return as_base + (stage * kBM * kAfDenseBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return b_codes_base + (stage * kBN * kAfDenseCodeStride);
  };
  const auto sb_stage = [&](int stage) -> uint2* {
    return b_sb_base + (stage * kBN * kSbRowStride);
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

  const std::uint32_t steps = w.k / kAfDenseBK;
  const bool grp32 = (w.group == 32U);

  // B loader geometry: 2 threads/row (br = tid >> 1, half = tid & 1), 1 x 16B copy/thread.
  // For kGlu, each warp's 32 B rows hold 16 gate rows (nt = 0, 1) followed by
  // the same 16 up rows (nt = 2, 3) so SwiGLU runs purely in registers.
  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const bool b_up = kGlu && ((br & 16U) != 0U);
  const std::uint32_t bn = kGlu ? (n0 + ((br >> 5U) * 16U) + (br & 15U)) : (n0 + br);
  const bool b_live = bn < a.outputs;
  const Operand& bw = b_up ? a.w2 : a.w;
  const bool b_aligned16 =
      ((reinterpret_cast<std::uintptr_t>(bw.data) & 15U) == 0U) && ((bw.row_bytes & 15U) == 0U);
  const std::uint8_t b_elem = bw.scale_type & kAffineScaleElement;
  const std::uint32_t b_elem_bytes = (b_elem == 3U) ? 4U : 2U;
  const std::uint32_t b_row = (b_up ? a.first2 : a.first) + (b_live ? bn : 0U);
  const std::uint8_t* const b_row_data =
      bw.data + (static_cast<std::uint64_t>(b_row) * bw.row_bytes);
  const std::uint64_t b_scale_row =
      static_cast<std::uint64_t>(b_row) * static_cast<std::uint64_t>(bw.scale_row_bytes);

  // A loader geometry (kAfDenseBK == 64: 8 chunks of 8 BF16s/row, or 16 chunks of 4 F32s/row).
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

  // half == 0 caches 8 BF16 scales; half == 1 caches 8 BF16 biases (or handles zero-point).
  // Issued in issue_async and consumed in commit_sb after the current stage's MMAs.
  const std::uint64_t b_zero_row =
      kZeroPoint ? (((static_cast<std::uint64_t>(bw.k / bw.group) * 4U) + 7U) / 8U) : 0ULL;
  const std::uint8_t* const b_zp_ptr =
      (kZeroPoint && bw.biases != nullptr)
          ? (bw.biases + (static_cast<std::uint64_t>(b_row) * b_zero_row))
          : nullptr;
  const std::uint8_t* const sb_ptr =
      kZeroPoint ? bw.scales : ((half == 0U) ? bw.scales : bw.biases);
  const bool sb_vec8 = kBf16Scale && (bw.group == 128U || bw.group == 64U || bw.group == 32U) &&
                       ((bw.scale_row_bytes & 15U) == 0U) &&
                       ((reinterpret_cast<std::uintptr_t>(bw.scales) & 15U) == 0U) &&
                       (kZeroPoint || bw.biases == nullptr ||
                        ((reinterpret_cast<std::uintptr_t>(bw.biases) & 15U) == 0U));
  const bool grp128 = (bw.group == 128U);
  uint4 sb_cache = make_uint4(0U, 0U, 0U, 0U);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const bool stream_b = (grid_m <= 2U) && (static_cast<std::uint64_t>(a.outputs) * bw.row_bytes) >
                                              kAffineStreamWeightsBytes;
  const std::uint64_t l2_evict_policy = stream_b ? MakeL2EvictFirstPolicy() : 0ULL;
#else
  constexpr bool stream_b = false;
  constexpr std::uint64_t l2_evict_policy = 0ULL;
#endif

  auto issue_async = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kAfDenseBK;
    // 1. B raw 4-bit codes via cp.async.cg (XOR-swizzled by (br >> 2) & 1 for 0 bank conflicts).
    const std::uint32_t swz_half = half ^ ((br >> 2U) & 1U);
    std::uint8_t* const b_dst = bc_stage(stage) + (br * kAfDenseCodeStride) + (swz_half * 16U);
    if (b_live) {
      const std::uint8_t* const b_src = b_row_data + (st * 32U) + (half * 16U);
      if (b_aligned16) {
        if (stream_b) {
          CpAsync16EvictFirst(b_dst, b_src, l2_evict_policy);
        } else {
          CpAsync16(b_dst, b_src);
        }
      } else {
        const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b_src));
        const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
        *reinterpret_cast<uint2*>(b_dst) = lo;
        *reinterpret_cast<uint2*>(b_dst + 8U) = hi;
      }
    } else {
      *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
    }
    // 2. A tile into XOR-swizzled smem (issued before scales so DMA starts immediately).
    __nv_bfloat16* const a_stage = as_stage(stage);
    if constexpr (kBf16In) {
      constexpr int kARows = kBM / 32;
      const __nv_bfloat16* a_src = a_bf16_base + k0;
      if (a_full) {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          CpAsync16(a_stage + (r * kAfDenseBK) + (s_c8 * 8U), a_src);
          a_src += a_stride32;
        }
      } else {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          __nv_bfloat16* const a_dst = a_stage + (r * kAfDenseBK) + (s_c8 * 8U);
          if (m0 + r < a.rows) {
            CpAsync16(a_dst, a_src);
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
        __nv_bfloat16* const a_dst = a_stage + (r * kAfDenseBK) + (s_c8 * 8U) + sub4;
        const float4 v =
            (m0 + r < a.rows)
                ? __ldg(reinterpret_cast<const float4*>(
                      a.x + (static_cast<std::uint64_t>(m0 + r) * a.x_stride) + k0 + acol_f32))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<uint2*>(a_dst) = make_uint2(decode::PackPair<__nv_bfloat16>(v.x, v.y),
                                                      decode::PackPair<__nv_bfloat16>(v.z, v.w));
      }
    }
    CpAsyncCommit();
    // 3. Issue non-blocking 8-group scale/bias uint4 load (overlapped with current stage's MMAs).
    if constexpr (kBf16Scale) {
      if (b_live && (!kZeroPoint || half == 0U) && sb_ptr != nullptr) {
        const bool vec8_ok = sb_vec8 && (grp32    ? (((st & ~3U) + 4U) <= steps)
                                         : grp128 ? ((((st >> 1U) & ~7U) + 8U) <= (steps >> 1U))
                                                  : (((st & ~7U) + 8U) <= steps));
        if (vec8_ok) {
          const std::uint32_t reload = grp32 ? (st & 3U) : (grp128 ? (st & 15U) : (st & 7U));
          if (reload == 0U) {
            const std::uint64_t at =
                b_scale_row +
                (static_cast<std::uint64_t>(grp32 ? (st * 2U) : (grp128 ? (st >> 1U) : st)) * 2U);
            sb_cache = stream_b ? LoadGlobalEvictFirstU4(sb_ptr + at, l2_evict_policy)
                                : __ldg(reinterpret_cast<const uint4*>(sb_ptr + at));
          }
        }
      }
    }
  };

  auto commit_sb = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kAfDenseBK;
    uint2* const sb_dst = sb_stage(stage);
    if constexpr (kBf16Scale) {
      std::uint32_t packed = 0U;
      if constexpr (kZeroPoint) {
        if (half == 1U) {
          if (b_live) {
            if (b_zp_ptr == nullptr) {
              packed = Element2<__nv_bfloat16>::kMagic | 8U | (8U << 16U);  // 128 + 8 in each BF16
            } else if (grp32) {
              const std::uint32_t g0 = k0 / 32U;
              const std::uint32_t zb0 = __ldg(b_zp_ptr + (g0 >> 1U));
              const std::uint32_t z0 = (g0 & 1U) != 0U ? ((zb0 >> 4U) & 15U) : (zb0 & 15U);
              const std::uint32_t g1 = g0 + 1U;
              const std::uint32_t zb1 = __ldg(b_zp_ptr + (g1 >> 1U));
              const std::uint32_t z1 = (g1 & 1U) != 0U ? ((zb1 >> 4U) & 15U) : (zb1 & 15U);
              packed = Element2<__nv_bfloat16>::kMagic | z0 | (z1 << 16U);
            } else {
              const std::uint32_t grp = k0 / bw.group;
              const std::uint32_t zb = __ldg(b_zp_ptr + (grp >> 1U));
              const std::uint32_t z = (grp & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U);
              packed = Element2<__nv_bfloat16>::kMagic | z | (z << 16U);
            }
          } else {
            packed = Element2<__nv_bfloat16>::kMagic;
          }
          reinterpret_cast<std::uint32_t*>(sb_dst)[(br * 2U) + 1U] = packed;
          return;
        }
      }
      if (b_live && sb_ptr != nullptr) {
        const bool vec8_ok = sb_vec8 && (grp32    ? (((st & ~3U) + 4U) <= steps)
                                         : grp128 ? ((((st >> 1U) & ~7U) + 8U) <= (steps >> 1U))
                                                  : (((st & ~7U) + 8U) <= steps));
        if (vec8_ok) {
          if (grp32) {
            const std::uint32_t widx = st & 3U;
            packed = (widx == 0U)   ? sb_cache.x
                     : (widx == 1U) ? sb_cache.y
                     : (widx == 2U) ? sb_cache.z
                                    : sb_cache.w;
          } else {
            const std::uint32_t idx = grp128 ? ((st >> 1U) & 7U) : (st & 7U);
            const std::uint32_t widx = idx >> 1U;
            const std::uint32_t sw = (widx == 0U)   ? sb_cache.x
                                     : (widx == 1U) ? sb_cache.y
                                     : (widx == 2U) ? sb_cache.z
                                                    : sb_cache.w;
            packed = SplatBf16Half(sw, (idx & 1U) != 0U);
          }
        } else {
          if (grp32) {
            const std::uint32_t g0 = k0 / 32U;
            const std::uint64_t at0 = b_scale_row + (static_cast<std::uint64_t>(g0) * 2U);
            const std::uint32_t v0 = AffineScalarBits(sb_ptr + at0, 2U);
            const std::uint32_t v1 = AffineScalarBits(sb_ptr + at0 + 2U, 2U);
            packed = v0 | (v1 << 16U);
          } else {
            const std::uint32_t grp = k0 / bw.group;
            const std::uint64_t at = b_scale_row + (static_cast<std::uint64_t>(grp) * 2U);
            const std::uint32_t v0 = AffineScalarBits(sb_ptr + at, 2U);
            packed = v0 | (v0 << 16U);
          }
        }
      }
      reinterpret_cast<std::uint32_t*>(sb_dst)[(br * 2U) + half] = packed;
    } else {
      if (grp32 || half == 0U) {
        if (b_live) {
          const std::uint32_t grp = (k0 + (half * 32U)) / bw.group;
          const std::uint64_t at = b_scale_row + (static_cast<std::uint64_t>(grp) * b_elem_bytes);
          const std::uint32_t s_bits = AffineScalarBits(bw.scales + at, b_elem);
          const float sv = AffineScalar(s_bits, b_elem);
          float bv = 0.0f;
          if constexpr (kZeroPoint) {
            std::uint32_t z = 8U;
            if (b_zp_ptr != nullptr) {
              const std::uint32_t zb = __ldg(b_zp_ptr + (grp >> 1U));
              z = (grp & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U);
            }
            bv = -static_cast<float>(z) * sv;
          } else if (bw.biases != nullptr) {
            const std::uint32_t b_bits = AffineScalarBits(bw.biases + at, b_elem);
            bv = AffineScalar(b_bits, b_elem);
            if ((bw.scale_type & kAffineFractionalOffset) != 0U) bv *= sv;
          }
          sb_dst[(br * 2U) + half] = make_uint2(__float_as_uint(sv), __float_as_uint(bv));
        } else {
          sb_dst[(br * 2U) + half] = make_uint2(0U, 0U);
        }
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

  // Prologue: prime kStages - 1 stages in flight.
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_async(static_cast<std::uint32_t>(s), s);
      commit_sb(static_cast<std::uint32_t>(s), s);
    } else {
      CpAsyncCommit();
    }
  }

  const std::uint32_t row_b_base = (wn * static_cast<std::uint32_t>(kBN / 4)) + g;
  const std::uint32_t b_swz = (g & 4U) << 2U;  // 0 for g=0..3, 16 for g=4..7
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_r7 = lane & 7U;
  const std::uint32_t lane_c8 = lane >> 4U;

  for (std::uint32_t st = 0; st < steps; ++st) {
    CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    const int nxt_stage = static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages));
    if (nxt_st < steps) {
      issue_async(nxt_st, nxt_stage);
    } else {
      CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const __nv_bfloat16* const a_cur = as_stage(cur);
    const std::uint8_t* const bc_cur = bc_stage(cur);
    const uint2* const sb_cur = sb_stage(cur);

    uint2 sb_raw[kNt];
    uint2 sb[kNt];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      if constexpr (kBf16Scale) {
        sb_raw[nt] = sb_cur[row_b_base + (static_cast<std::uint32_t>(nt) * 8U)];
        sb[nt] = grp32 ? make_uint2(SplatBf16Half(sb_raw[nt].x, false),
                                    SplatBf16Half(sb_raw[nt].y, false))
                       : sb_raw[nt];
      } else {
        sb[nt] = sb_cur[(row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * 2U];
      }
    }

    std::uint32_t af[2][4];
    {
      const std::uint32_t s_c8_0 = lane_c8 ^ lane_r7;
      LdMatrix4(af[0], a_cur + (a_row_base * kAfDenseBK) + (s_c8_0 * 8U));
    }

#pragma unroll
    for (int kk = 0; kk < kAfDenseBK; kk += 16) {
      if (grp32 && kk == 32) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          if constexpr (kBf16Scale) {
            sb[nt] =
                make_uint2(SplatBf16Half(sb_raw[nt].x, true), SplatBf16Half(sb_raw[nt].y, true));
          } else {
            sb[nt] = sb_cur[((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * 2U) + 1U];
          }
        }
      }
      const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
      const std::uint32_t s_c8_nxt =
          ((static_cast<std::uint32_t>(kk + 16) >> 3U) + lane_c8) ^ lane_r7;
      const std::uint32_t boff = ((static_cast<std::uint32_t>(kk) >> 1U) + q) ^ b_swz;
      std::uint32_t b0[kNt];
      std::uint32_t b1[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t bidx =
            ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kAfDenseCodeStride) + boff;
        const std::uint32_t p0 = bc_cur[bidx];
        const std::uint32_t p1 = bc_cur[bidx + 4U];
        if constexpr (kBf16Scale) {
          if constexpr (kZeroPoint) {
            b0[nt] = AffineDecodePairBf16Zp(p0, sb[nt].x, sb[nt].y);
            b1[nt] = AffineDecodePairBf16Zp(p1, sb[nt].x, sb[nt].y);
          } else {
            b0[nt] = AffineDecodePairBf16(p0, sb[nt].x, sb[nt].y);
            b1[nt] = AffineDecodePairBf16(p1, sb[nt].x, sb[nt].y);
          }
        } else {
          const float sx = __uint_as_float(sb[nt].x);
          const float sy = __uint_as_float(sb[nt].y);
          b0[nt] = PackBf16PairF32(fmaf(sx, static_cast<float>(p0 & 15U), sy),
                                   fmaf(sx, static_cast<float>(p0 >> 4U), sy));
          b1[nt] = PackBf16PairF32(fmaf(sx, static_cast<float>(p1 & 15U), sy),
                                   fmaf(sx, static_cast<float>(p1 >> 4U), sy));
        }
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          LdMatrix4(af[(mt + 1) & 1],
                    a_cur +
                        ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kAfDenseBK) +
                        (s_c8 * 8U));
        } else if (kk + 16 < kAfDenseBK) {
          LdMatrix4(af[(mt + 1) & 1], a_cur + (a_row_base * kAfDenseBK) + (s_c8_nxt * 8U));
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          Mma<__nv_bfloat16>(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
        }
      }
    }

    if (nxt_st < steps) {
      commit_sb(nxt_st, nxt_stage);
    }
  }
  CpAsyncWait<0>();
  __syncthreads();

  // Epilogue: vectorized float2 / packed BF16 stores where aligned.
  auto store_pair = [&](std::uint32_t row, std::uint32_t col, float v0, float v1) {
    if (row >= a.rows || col >= a.outputs) return;
    if constexpr (kBf16Out) {
      __nv_bfloat16* const dst = static_cast<__nv_bfloat16*>(a.y_bf16) +
                                 (static_cast<std::uint64_t>(row) * a.y_stride) + col;
      if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U)) {
        *reinterpret_cast<std::uint32_t*>(dst) = PackBf16PairF32(v0, v1);
      } else {
        dst[0] = FromFloat<__nv_bfloat16>(v0);
        if (col + 1U < a.outputs) dst[1] = FromFloat<__nv_bfloat16>(v1);
      }
    } else {
      float* const dst = a.y + (static_cast<std::uint64_t>(row) * a.y_stride) + col;
      if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
        if (a.rows >= 512U) {
          __stcs(reinterpret_cast<float2*>(dst), make_float2(v0, v1));
        } else {
          *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
        }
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
      const float rsg0 = (col < a.outputs) ? RowScale(a.w, a.first + col) : 1.0f;
      const float rsg1 = (col + 1U < a.outputs) ? RowScale(a.w, a.first + col + 1U) : 1.0f;
      const float rsu0 = (col < a.outputs) ? RowScale(a.w2, a.first2 + col) : 1.0f;
      const float rsu1 = (col + 1U < a.outputs) ? RowScale(a.w2, a.first2 + col + 1U) : 1.0f;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                                 (static_cast<std::uint32_t>(mt) * 16U) + g;
        store_pair(r0, col, GgmlFastSwiGlu(c[mt][nt][0] * rsg0, c[mt][nt + (kNt / 2)][0] * rsu0),
                   GgmlFastSwiGlu(c[mt][nt][1] * rsg1, c[mt][nt + (kNt / 2)][1] * rsu1));
        store_pair(r0 + 8U, col,
                   GgmlFastSwiGlu(c[mt][nt][2] * rsg0, c[mt][nt + (kNt / 2)][2] * rsu0),
                   GgmlFastSwiGlu(c[mt][nt][3] * rsg1, c[mt][nt + (kNt / 2)][3] * rsu1));
      }
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t col = n0 + (wn * static_cast<std::uint32_t>(kBN / 4)) +
                                (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
      const float rs0 = (col < a.outputs) ? RowScale(w, a.first + col) : 1.0f;
      const float rs1 = (col + 1U < a.outputs) ? RowScale(w, a.first + col + 1U) : 1.0f;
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
  (void)l2_group;
#endif
}

// W20B: Unified small-M (M = 1..16) contiguous-row register-direct Tensor-Core
// 4-bit bias-mode BF16-scale affine QMM kernels. Each 4 consecutive lanes
// (q = 0..3) issue a 128-byte contiguous L1::no_allocate.L2::256B weight burst
// along one output row (K_STEP = 256, rows g and g+8) and broadcast packed
// weight words directly to m16n8k16 BF16 MMA via intra-quad __shfl_sync with
// zero SMEM weight bounce. For M <= 8, kNWarps=1 split-K warps stride across K
// (512B contiguous per row across 4 warps) with zero __syncthreads() in the
// K-loop, 79 regs, and STACK:0.
inline constexpr int kQmmContigXStride =
    128 + 4;  // 128 uint32_t (256 BF16) + 4 pad (0 bank conflicts)

__device__ __forceinline__ std::uint32_t AffineUnpackCenterBf16(std::uint32_t byte_val) {
  constexpr std::uint32_t kMagic = Element2<__nv_bfloat16>::kMagic;
  constexpr std::uint32_t kCenter = kMagic | 8U | (8U << 16U);  // 128.0f + 8.0f in each BF16
  const std::uint32_t b = byte_val & 0xFFU;
  const std::uint32_t m_bits = (((b | (b << 12U)) & 0x000F000FU) | kMagic);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  std::uint32_t q_bits = 0U;
  asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(q_bits) : "r"(m_bits), "r"(kCenter));
  return q_bits;
#else
  __nv_bfloat162 m, ctr;
  memcpy(&m, &m_bits, 4);
  memcpy(&ctr, &kCenter, 4);
  const __nv_bfloat162 r = __hsub2(m, ctr);
  std::uint32_t out = 0U;
  memcpy(&out, &r, 4);
  return out;
#endif
}

template <int kTileM, int kNWarps, int kKWarps, bool kGrp32, bool kBf16In, bool kBf16Out, bool kGlu>
__global__ void __launch_bounds__((kNWarps * kKWarps) * 32,
                                  (kNWarps == 1 && kKWarps == 4 && kTileM <= 8 && !kGlu)
                                      ? 6
                                      : ((kNWarps == 1 && kKWarps == 2 && kTileM <= 8 && !kGlu)
                                             ? 8
                                             : 4)) AffineQmmVec256Kernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kMt = (kTileM + 7) / 8;
  constexpr int kBN = kNWarps * 16;
  constexpr int kWSlots = kGlu ? 32 : 16;
  constexpr int kSubG = kGrp32 ? 8 : 4;
  constexpr int kXBufs = (kNWarps == 1) ? kKWarps : 2;
  constexpr bool kDblBufW = (kNWarps > 1 && !(kTileM > 8 && kGrp32));
  constexpr bool kStridedK = (kNWarps == 1 && kKWarps > 1);
  union Smem {
    struct {
      std::uint32_t x[kXBufs][kTileM][kQmmContigXStride];
      float x_sum[kXBufs][kSubG][kTileM];
    } pipe;
    float red[kKWarps][kTileM][kWSlots];
  };
  __shared__ __align__(16) Smem sm;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wn = (kNWarps == 1) ? 0U : warp;
  const std::uint32_t wk = (kKWarps == 1) ? 0U : warp;
  const std::uint32_t g = lane >> 2U;  // 0..7
  const std::uint32_t q = lane & 3U;   // 0..3
  const std::uint32_t shift = q << 3U;

  const std::uint32_t n0 = (blockIdx.x * static_cast<std::uint32_t>(kBN)) + (wn * 16U);
  const bool live0 = (n0 + g) < a.outputs;
  const bool live1 = (n0 + g + 8U) < a.outputs;

  const std::uint32_t r0 = a.first + (live0 ? (n0 + g) : 0U);
  const std::uint32_t r1 = a.first + (live1 ? (n0 + g + 8U) : 0U);
  const std::uint8_t* const w0_row = a.w.data + (static_cast<std::uint64_t>(r0) * a.w.row_bytes);
  const std::uint8_t* const s0_row =
      a.w.scales + (static_cast<std::uint64_t>(r0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_row =
      a.w.biases != nullptr ? a.w.biases + (static_cast<std::uint64_t>(r0) * a.w.scale_row_bytes)
                            : nullptr;
  const std::uint64_t w0_delta = static_cast<std::uint64_t>(r1 - r0) * a.w.row_bytes;
  const std::uint64_t s0_delta = static_cast<std::uint64_t>(r1 - r0) * a.w.scale_row_bytes;

  const std::uint32_t r2 = kGlu ? (a.first2 + (live0 ? (n0 + g) : 0U)) : 0U;
  const std::uint32_t r3 = kGlu ? (a.first2 + (live1 ? (n0 + g + 8U) : 0U)) : 0U;
  const std::uint8_t* const w2_row =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(r2) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s2_row =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(r2) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b2_row =
      (kGlu && a.w2.biases != nullptr)
          ? (a.w2.biases + (static_cast<std::uint64_t>(r2) * a.w2.scale_row_bytes))
          : nullptr;
  const std::uint64_t w2_delta =
      kGlu ? (static_cast<std::uint64_t>(r3 - r2) * a.w2.row_bytes) : 0ULL;
  const std::uint64_t s2_delta =
      kGlu ? (static_cast<std::uint64_t>(r3 - r2) * a.w2.scale_row_bytes) : 0ULL;

  const std::uint32_t total_g64 = a.w.k >> 6U;
  const std::uint32_t total_steps = (total_g64 + 3U) >> 2U;
  const std::uint32_t total_k_warps = gridDim.y * static_cast<std::uint32_t>(kKWarps);
  const std::uint32_t global_wk = (blockIdx.y * static_cast<std::uint32_t>(kKWarps)) + wk;
  const std::uint32_t st_begin =
      kStridedK ? global_wk : ((total_steps * global_wk) / total_k_warps);
  const std::uint32_t st_end =
      kStridedK ? total_steps : ((total_steps * (global_wk + 1U)) / total_k_warps);
  const std::uint32_t st_inc = kStridedK ? total_k_warps : 1U;
  if (st_begin < st_end && q == 0U) {
    const std::uint32_t g64 = st_begin * 4U;
    if (g64 < total_g64) {
      const std::uint64_t woff = static_cast<std::uint64_t>(g64) << 5U;
      if (live0) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(w0_row + woff));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(s0_row));
        if (b0_row != nullptr) asm volatile("prefetch.global.L2 [%0];" ::"l"(b0_row));
      }
      if (live1) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(w0_row + w0_delta + woff));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(s0_row + s0_delta));
        if (b0_row != nullptr) asm volatile("prefetch.global.L2 [%0];" ::"l"(b0_row + s0_delta));
      }
      if constexpr (kGlu) {
        if (live0) asm volatile("prefetch.global.L2 [%0];" ::"l"(w2_row + woff));
        if (live1) asm volatile("prefetch.global.L2 [%0];" ::"l"(w2_row + w2_delta + woff));
      }
    }
  }
  DecodePdlSync();
  const auto* const x_bf16 = static_cast<const __nv_bfloat16*>(a.x_bf16);

  auto load_pair = [&](std::uint32_t st, const std::uint8_t* wr, const std::uint8_t* sr,
                       const std::uint8_t* br, std::uint64_t wd, std::uint64_t sd, AffineVec256& w0,
                       AffineVec256& w1, std::uint32_t& sv0, std::uint32_t& bv0, std::uint32_t& sv1,
                       std::uint32_t& bv1) {
    const std::uint32_t g64 = (st * 4U) + q;
    if (g64 < total_g64) {
      const std::uint64_t woff = static_cast<std::uint64_t>(g64) << 5U;
      if (live0) {
        w0 = LoadAffine256NoAlloc(wr + woff);
        if constexpr (kGrp32) {
          sv0 = __ldg(reinterpret_cast<const std::uint32_t*>(sr) + g64);
          bv0 = (br != nullptr) ? __ldg(reinterpret_cast<const std::uint32_t*>(br) + g64) : 0U;
        } else {
          const std::uint16_t s16 = __ldg(reinterpret_cast<const std::uint16_t*>(sr) + g64);
          const std::uint16_t b16 =
              (br != nullptr) ? __ldg(reinterpret_cast<const std::uint16_t*>(br) + g64) : 0U;
          sv0 = static_cast<std::uint32_t>(s16) | (static_cast<std::uint32_t>(b16) << 16U);
          bv0 = 0U;
        }
      } else {
        w0.lo = make_uint4(0U, 0U, 0U, 0U);
        w0.hi = make_uint4(0U, 0U, 0U, 0U);
        sv0 = 0U;
        bv0 = 0U;
      }
      if (live1) {
        w1 = LoadAffine256NoAlloc(wr + wd + woff);
        if constexpr (kGrp32) {
          sv1 = __ldg(reinterpret_cast<const std::uint32_t*>(sr + sd) + g64);
          bv1 = (br != nullptr) ? __ldg(reinterpret_cast<const std::uint32_t*>(br + sd) + g64) : 0U;
        } else {
          const std::uint16_t s16 = __ldg(reinterpret_cast<const std::uint16_t*>(sr + sd) + g64);
          const std::uint16_t b16 =
              (br != nullptr) ? __ldg(reinterpret_cast<const std::uint16_t*>(br + sd) + g64) : 0U;
          sv1 = static_cast<std::uint32_t>(s16) | (static_cast<std::uint32_t>(b16) << 16U);
          bv1 = 0U;
        }
      } else {
        w1.lo = make_uint4(0U, 0U, 0U, 0U);
        w1.hi = make_uint4(0U, 0U, 0U, 0U);
        sv1 = 0U;
        bv1 = 0U;
      }
    } else {
      w0.lo = make_uint4(0U, 0U, 0U, 0U);
      w0.hi = make_uint4(0U, 0U, 0U, 0U);
      sv0 = 0U;
      bv0 = 0U;
      w1.lo = make_uint4(0U, 0U, 0U, 0U);
      w1.hi = make_uint4(0U, 0U, 0U, 0U);
      sv1 = 0U;
      bv1 = 0U;
    }
  };

  auto stage_x_row = [&](std::uint32_t x_slot, std::uint32_t xr, std::uint32_t xc,
                         std::uint32_t k0) {
    float sx = 0.0f;
    if (xr < a.rows) {
      const std::uint32_t k_idx = k0 + (xc * 8U);
      uint4 xv = make_uint4(0U, 0U, 0U, 0U);
      if (k_idx < a.w.k) {
        if constexpr (kBf16In) {
          xv = *reinterpret_cast<const uint4*>(
              x_bf16 + (static_cast<std::uint64_t>(xr) * a.x_stride) + k_idx);
          sx = AffineSum8Bf16(xv);
        } else {
          const float* const xp = a.x + (static_cast<std::uint64_t>(xr) * a.x_stride) + k_idx;
          const float4 v0 = *reinterpret_cast<const float4*>(xp);
          const float4 v1 = *reinterpret_cast<const float4*>(xp + 4U);
          xv = make_uint4(PackBf16PairF32(v0.x, v0.y), PackBf16PairF32(v0.z, v0.w),
                          PackBf16PairF32(v1.x, v1.y), PackBf16PairF32(v1.z, v1.w));
          sx = AffineSum8Bf16(xv);
        }
      }
      *reinterpret_cast<uint4*>(&sm.pipe.x[x_slot][xr][xc * 4U]) = xv;
    }
    sx += __shfl_xor_sync(0xFFFFFFFFU, sx, 1);
    sx += __shfl_xor_sync(0xFFFFFFFFU, sx, 2);
    if constexpr (!kGrp32) {
      sx += __shfl_xor_sync(0xFFFFFFFFU, sx, 4);
      if (xr < a.rows && (xc & 7U) == 0U) sm.pipe.x_sum[x_slot][xc >> 3U][xr] = sx;
    } else {
      if (xr < a.rows && (xc & 3U) == 0U) sm.pipe.x_sum[x_slot][xc >> 2U][xr] = sx;
    }
  };

  auto mma_accumulate = [&](std::uint32_t xs_idx, const AffineVec256& w0, const AffineVec256& w1,
                            std::uint32_t sv0, std::uint32_t bv0, std::uint32_t sv1,
                            std::uint32_t bv1, float (&acc)[kMt][4]) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const std::uint32_t sv0_h = __shfl_sync(0xFFFFFFFFU, sv0, h, 4);
      const std::uint32_t sv1_h = __shfl_sync(0xFFFFFFFFU, sv1, h, 4);
      std::uint32_t bv0_h = 0U;
      std::uint32_t bv1_h = 0U;
      if constexpr (kGrp32) {
        bv0_h = __shfl_sync(0xFFFFFFFFU, bv0, h, 4);
        bv1_h = __shfl_sync(0xFFFFFFFFU, bv1, h, 4);
      }
      auto run_half = [&](int sub, std::uint32_t wa0, std::uint32_t wb0, std::uint32_t wa1,
                          std::uint32_t wb1, std::uint32_t wc0, std::uint32_t wd0,
                          std::uint32_t wc1, std::uint32_t wd1, float (&part)[kMt][4]) {
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, wa0, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, wb0, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, wa1, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, wb1, h, 4);
          const std::uint32_t af[4] = {
              AffineUnpackCenterBf16(u0 >> shift), AffineUnpackCenterBf16(v0 >> shift),
              AffineUnpackCenterBf16(u1 >> shift), AffineUnpackCenterBf16(v1 >> shift)};
          const std::uint32_t xoff =
              (static_cast<std::uint32_t>(h) * 32U) + (static_cast<std::uint32_t>(sub) * 16U) + q;
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t xr = (static_cast<std::uint32_t>(mt) * 8U) + g;
            const std::uint32_t xb0 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff] : 0U;
            const std::uint32_t xb1 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff + 4U] : 0U;
            Mma<__nv_bfloat16>(part[mt], af, xb0, xb1);
          }
        }
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, wc0, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, wd0, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, wc1, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, wd1, h, 4);
          const std::uint32_t af[4] = {
              AffineUnpackCenterBf16(u0 >> shift), AffineUnpackCenterBf16(v0 >> shift),
              AffineUnpackCenterBf16(u1 >> shift), AffineUnpackCenterBf16(v1 >> shift)};
          const std::uint32_t xoff = (static_cast<std::uint32_t>(h) * 32U) +
                                     (static_cast<std::uint32_t>(sub) * 16U) + 8U + q;
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t xr = (static_cast<std::uint32_t>(mt) * 8U) + g;
            const std::uint32_t xb0 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff] : 0U;
            const std::uint32_t xb1 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff + 4U] : 0U;
            Mma<__nv_bfloat16>(part[mt], af, xb0, xb1);
          }
        }
      };

      if constexpr (kGrp32) {
        float part0[kMt][4];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
          for (int l = 0; l < 4; ++l) part0[mt][l] = 0.0f;
        }
        run_half(0, w0.lo.x, w0.lo.y, w1.lo.x, w1.lo.y, w0.lo.z, w0.lo.w, w1.lo.z, w1.lo.w, part0);
        {
          const float s0 = __uint_as_float(sv0_h << 16U);
          const float o0 = fmaf(8.0f, s0, __uint_as_float(bv0_h << 16U));
          const float s1 = __uint_as_float(sv1_h << 16U);
          const float o1 = fmaf(8.0f, s1, __uint_as_float(bv1_h << 16U));
          const int sg = h * 2;
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
            const float sx0 = (t0 < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0] : 0.0f;
            const float sx1 = (t0 + 1U < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0 + 1U] : 0.0f;
            acc[mt][0] = fmaf(s0, part0[mt][0], fmaf(o0, sx0, acc[mt][0]));
            acc[mt][1] = fmaf(s0, part0[mt][1], fmaf(o0, sx1, acc[mt][1]));
            acc[mt][2] = fmaf(s1, part0[mt][2], fmaf(o1, sx0, acc[mt][2]));
            acc[mt][3] = fmaf(s1, part0[mt][3], fmaf(o1, sx1, acc[mt][3]));
          }
        }
        float part1[kMt][4];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
          for (int l = 0; l < 4; ++l) part1[mt][l] = 0.0f;
        }
        run_half(1, w0.hi.x, w0.hi.y, w1.hi.x, w1.hi.y, w0.hi.z, w0.hi.w, w1.hi.z, w1.hi.w, part1);
        {
          const float s0 = __uint_as_float(sv0_h & ~0xFFFFU);
          const float o0 = fmaf(8.0f, s0, __uint_as_float(bv0_h & ~0xFFFFU));
          const float s1 = __uint_as_float(sv1_h & ~0xFFFFU);
          const float o1 = fmaf(8.0f, s1, __uint_as_float(bv1_h & ~0xFFFFU));
          const int sg = (h * 2) + 1;
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
            const float sx0 = (t0 < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0] : 0.0f;
            const float sx1 = (t0 + 1U < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0 + 1U] : 0.0f;
            acc[mt][0] = fmaf(s0, part1[mt][0], fmaf(o0, sx0, acc[mt][0]));
            acc[mt][1] = fmaf(s0, part1[mt][1], fmaf(o0, sx1, acc[mt][1]));
            acc[mt][2] = fmaf(s1, part1[mt][2], fmaf(o1, sx0, acc[mt][2]));
            acc[mt][3] = fmaf(s1, part1[mt][3], fmaf(o1, sx1, acc[mt][3]));
          }
        }
      } else {
        float part[kMt][4];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
          for (int l = 0; l < 4; ++l) part[mt][l] = 0.0f;
        }
        run_half(0, w0.lo.x, w0.lo.y, w1.lo.x, w1.lo.y, w0.lo.z, w0.lo.w, w1.lo.z, w1.lo.w, part);
        run_half(1, w0.hi.x, w0.hi.y, w1.hi.x, w1.hi.y, w0.hi.z, w0.hi.w, w1.hi.z, w1.hi.w, part);
        const float s0 = __uint_as_float(sv0_h << 16U);
        const float o0 = fmaf(8.0f, s0, __uint_as_float(sv0_h & ~0xFFFFU));
        const float s1 = __uint_as_float(sv1_h << 16U);
        const float o1 = fmaf(8.0f, s1, __uint_as_float(sv1_h & ~0xFFFFU));
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
          const float sx0 = (t0 < a.rows) ? sm.pipe.x_sum[xs_idx][h][t0] : 0.0f;
          const float sx1 = (t0 + 1U < a.rows) ? sm.pipe.x_sum[xs_idx][h][t0 + 1U] : 0.0f;
          acc[mt][0] = fmaf(s0, part[mt][0], fmaf(o0, sx0, acc[mt][0]));
          acc[mt][1] = fmaf(s0, part[mt][1], fmaf(o0, sx1, acc[mt][1]));
          acc[mt][2] = fmaf(s1, part[mt][2], fmaf(o1, sx0, acc[mt][2]));
          acc[mt][3] = fmaf(s1, part[mt][3], fmaf(o1, sx1, acc[mt][3]));
        }
      }
    }
  };

  float acc0[kMt][4];
  float acc1[kMt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      acc0[mt][l] = 0.0f;
      acc1[mt][l] = 0.0f;
    }
  }

  if (st_begin < st_end) {
    AffineVec256 w0_cur, w1_cur;
    std::uint32_t sv0_cur = 0U, bv0_cur = 0U, sv1_cur = 0U, bv1_cur = 0U;
    if constexpr (kDblBufW) {
      load_pair(st_begin, w0_row, s0_row, b0_row, w0_delta, s0_delta, w0_cur, w1_cur, sv0_cur,
                bv0_cur, sv1_cur, bv1_cur);
    }

    for (std::uint32_t st = st_begin; st < st_end; st += st_inc) {
      if constexpr (!kDblBufW) {
        load_pair(st, w0_row, s0_row, b0_row, w0_delta, s0_delta, w0_cur, w1_cur, sv0_cur, bv0_cur,
                  sv1_cur, bv1_cur);
      }
      const std::uint32_t k0 = st * 256U;
      const std::uint32_t xs_idx = (kNWarps == 1) ? wk : (st & 1U);
      if constexpr (kNWarps == 1) {
        for (std::uint32_t xr = 0U; xr < a.rows; ++xr) {
          stage_x_row(xs_idx, xr, lane, k0);
        }
        __syncwarp();
      } else {
#pragma unroll
        for (int r0 = 0; r0 < kTileM; r0 += 4) {
          stage_x_row(xs_idx, static_cast<std::uint32_t>(r0) + warp, lane, k0);
        }
        __syncthreads();
      }

      AffineVec256 w0_nxt, w1_nxt;
      std::uint32_t sv0_nxt = 0U, bv0_nxt = 0U, sv1_nxt = 0U, bv1_nxt = 0U;
      if constexpr (kDblBufW) {
        if (st + st_inc < st_end) {
          load_pair(st + st_inc, w0_row, s0_row, b0_row, w0_delta, s0_delta, w0_nxt, w1_nxt,
                    sv0_nxt, bv0_nxt, sv1_nxt, bv1_nxt);
        }
      }

      mma_accumulate(xs_idx, w0_cur, w1_cur, sv0_cur, bv0_cur, sv1_cur, bv1_cur, acc0);

      if constexpr (kGlu) {
        // Reuse the same weight registers for the up projection so kGlu stays register-lean.
        load_pair(st, w2_row, s2_row, b2_row, w2_delta, s2_delta, w0_cur, w1_cur, sv0_cur, bv0_cur,
                  sv1_cur, bv1_cur);
        mma_accumulate(xs_idx, w0_cur, w1_cur, sv0_cur, bv0_cur, sv1_cur, bv1_cur, acc1);
      }

      if constexpr (kDblBufW) {
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
        sv0_cur = sv0_nxt;
        bv0_cur = bv0_nxt;
        sv1_cur = sv1_nxt;
        bv1_cur = bv1_nxt;
      }
    }
  }
  DecodePdlLc();

  auto emit_value = [&](std::uint32_t r, std::uint32_t t, float v0, float v1) {
    const std::uint32_t n = n0 + r;
    if (n >= a.outputs || t >= a.rows) return;
    float out_v;
    if constexpr (kGlu) {
      const float g_val = v0 * RowScale(a.w, a.first + n);
      const float u_val = v1 * RowScale(a.w2, a.first2 + n);
      out_v = (a.glu == 0U) ? GgmlFastSwiGlu(g_val, u_val)
                            : Glu(a.glu, g_val, u_val, a.limit, a.up_limit);
    } else {
      out_v = v0 * RowScale(a.w, a.first + n);
      if constexpr (!kBf16Out) {
        if (a.c != nullptr) out_v += a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n];
      }
    }
    if constexpr (kBf16Out) {
      static_cast<__nv_bfloat16*>(a.y_bf16)[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
          __float2bfloat16(out_v);
    } else {
      a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = out_v;
    }
  };

  if constexpr (kKWarps == 1) {
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
      emit_value(g, t0, acc0[mt][0], acc1[mt][0]);
      emit_value(g, t0 + 1U, acc0[mt][1], acc1[mt][1]);
      emit_value(g + 8U, t0, acc0[mt][2], acc1[mt][2]);
      emit_value(g + 8U, t0 + 1U, acc0[mt][3], acc1[mt][3]);
    }
  } else {
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
      if (t0 < static_cast<std::uint32_t>(kTileM)) {
        sm.red[wk][t0][g] = acc0[mt][0];
        sm.red[wk][t0][g + 8U] = acc0[mt][2];
        if constexpr (kGlu) {
          sm.red[wk][t0][16U + g] = acc1[mt][0];
          sm.red[wk][t0][24U + g] = acc1[mt][2];
        }
      }
      if (t0 + 1U < static_cast<std::uint32_t>(kTileM)) {
        sm.red[wk][t0 + 1U][g] = acc0[mt][1];
        sm.red[wk][t0 + 1U][g + 8U] = acc0[mt][3];
        if constexpr (kGlu) {
          sm.red[wk][t0 + 1U][16U + g] = acc1[mt][1];
          sm.red[wk][t0 + 1U][24U + g] = acc1[mt][3];
        }
      }
    }
    __syncthreads();
    if (wk == 0U) {
      for (std::uint32_t idx = lane; idx < a.rows * static_cast<std::uint32_t>(kWSlots);
           idx += 32U) {
        const std::uint32_t slot = idx % static_cast<std::uint32_t>(kWSlots);
        const std::uint32_t t = idx / static_cast<std::uint32_t>(kWSlots);
        if constexpr (kKWarps == 2) {
          sm.red[0][t][slot] = sm.red[0][t][slot] + sm.red[1][t][slot];
        } else {
          sm.red[0][t][slot] =
              (sm.red[0][t][slot] + sm.red[1][t][slot]) + (sm.red[2][t][slot] + sm.red[3][t][slot]);
        }
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (gridDim.y > 1U) {
      cg::cluster_group cluster = cg::this_cluster();
      cluster.sync();
      if (cluster.block_rank() == 0U && wk == 0U) {
        for (std::uint32_t idx = lane; idx < a.rows * 16U; idx += 32U) {
          const std::uint32_t r = idx & 15U;
          const std::uint32_t t = idx >> 4U;
          if (n0 + r >= a.outputs) continue;
          float v0 = sm.red[0][t][r];
          float v1 = kGlu ? sm.red[0][t][16U + r] : 0.0f;
          for (std::uint32_t b = 1U; b < gridDim.y; ++b) {
            const float* other = cluster.map_shared_rank(&sm.red[0][0][0], b);
            v0 += other[(t * static_cast<std::uint32_t>(kWSlots)) + r];
            if constexpr (kGlu) {
              v1 += other[(t * static_cast<std::uint32_t>(kWSlots)) + 16U + r];
            }
          }
          emit_value(r, t, v0, v1);
        }
      }
      cluster.sync();
      return;
    }
#endif
    if (wk == 0U) {
      __syncwarp();
      for (std::uint32_t idx = lane; idx < a.rows * 16U; idx += 32U) {
        const std::uint32_t r = idx & 15U;
        const std::uint32_t t = idx >> 4U;
        if (n0 + r >= a.outputs) continue;
        emit_value(r, t, sm.red[0][t][r], kGlu ? sm.red[0][t][16U + r] : 0.0f);
      }
    }
  }
#else
  (void)a;
#endif
}

template <int kTileM, int kNWarps, int kKWarps, bool kGrp32>
__global__ void __launch_bounds__((kNWarps * kKWarps) * 32,
                                  (kNWarps == 1 && kKWarps == 4 && kTileM <= 8)
                                      ? 6
                                      : ((kNWarps == 1 && kKWarps == 2 && kTileM <= 8) ? 8 : 4))
    AffineQmmVec256MultiKernel(const MultiArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  DecodePdlSync();
  constexpr int kMt = (kTileM + 7) / 8;
  constexpr int kBN = kNWarps * 16;
  constexpr int kSubG = kGrp32 ? 8 : 4;
  constexpr int kXBufs = (kNWarps == 1) ? kKWarps : 2;
  constexpr bool kDblBufW = (kNWarps > 1 && !(kTileM > 8 && kGrp32));
  constexpr bool kStridedK = (kNWarps == 1 && kKWarps > 1);
  union Smem {
    struct {
      std::uint32_t x[kXBufs][kTileM][kQmmContigXStride];
      float x_sum[kXBufs][kSubG][kTileM];
    } pipe;
    float red[kKWarps][kTileM][16];
  };
  __shared__ __align__(16) Smem sm;

  std::uint32_t proj = 0U;
  std::uint32_t tile = blockIdx.x;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    const std::uint32_t tiles =
        (a.outputs[i] + static_cast<std::uint32_t>(kBN - 1)) / static_cast<std::uint32_t>(kBN);
    if (tile < tiles) {
      proj = i;
      break;
    }
    tile -= tiles;
  }
  const Operand& p = a.w[proj];
  const std::uint32_t first = a.first[proj];
  const std::uint32_t outputs = a.outputs[proj];
  float* const y_base = a.y[proj];
  const std::uint64_t y_stride = a.y_stride[proj];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wn = (kNWarps == 1) ? 0U : warp;
  const std::uint32_t wk = (kKWarps == 1) ? 0U : warp;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;
  const std::uint32_t shift = q << 3U;

  const std::uint32_t n0 = (tile * static_cast<std::uint32_t>(kBN)) + (wn * 16U);
  const bool live0 = (n0 + g) < outputs;
  const bool live1 = (n0 + g + 8U) < outputs;
  const std::uint32_t r0 = first + (live0 ? (n0 + g) : 0U);
  const std::uint32_t r1 = first + (live1 ? (n0 + g + 8U) : 0U);

  const std::uint8_t* const w0_row = p.data + (static_cast<std::uint64_t>(r0) * p.row_bytes);
  const std::uint8_t* const s0_row =
      p.scales + (static_cast<std::uint64_t>(r0) * p.scale_row_bytes);
  const std::uint8_t* const b0_row =
      p.biases != nullptr ? p.biases + (static_cast<std::uint64_t>(r0) * p.scale_row_bytes)
                          : nullptr;
  const std::uint64_t w_delta = static_cast<std::uint64_t>(r1 - r0) * p.row_bytes;
  const std::uint64_t s_delta = static_cast<std::uint64_t>(r1 - r0) * p.scale_row_bytes;

  const std::uint32_t total_g64 = p.k >> 6U;
  const std::uint32_t total_steps = (total_g64 + 3U) >> 2U;
  const std::uint32_t st_begin =
      kStridedK ? wk : ((total_steps * wk) / static_cast<std::uint32_t>(kKWarps));
  const std::uint32_t st_end =
      kStridedK ? total_steps : ((total_steps * (wk + 1U)) / static_cast<std::uint32_t>(kKWarps));
  const std::uint32_t st_inc = kStridedK ? static_cast<std::uint32_t>(kKWarps) : 1U;

  auto load_w = [&](std::uint32_t st, AffineVec256& w0, AffineVec256& w1, std::uint32_t& sv0,
                    std::uint32_t& bv0, std::uint32_t& sv1, std::uint32_t& bv1) {
    const std::uint32_t g64 = (st * 4U) + q;
    if (g64 < total_g64) {
      const std::uint64_t woff = static_cast<std::uint64_t>(g64) << 5U;
      if (live0) {
        w0 = LoadAffine256NoAlloc(w0_row + woff);
        if constexpr (kGrp32) {
          sv0 = __ldg(reinterpret_cast<const std::uint32_t*>(s0_row) + g64);
          bv0 = (b0_row != nullptr) ? __ldg(reinterpret_cast<const std::uint32_t*>(b0_row) + g64)
                                    : 0U;
        } else {
          const std::uint16_t s16 = __ldg(reinterpret_cast<const std::uint16_t*>(s0_row) + g64);
          const std::uint16_t b16 =
              (b0_row != nullptr) ? __ldg(reinterpret_cast<const std::uint16_t*>(b0_row) + g64)
                                  : 0U;
          sv0 = static_cast<std::uint32_t>(s16) | (static_cast<std::uint32_t>(b16) << 16U);
          bv0 = 0U;
        }
      } else {
        w0.lo = make_uint4(0U, 0U, 0U, 0U);
        w0.hi = make_uint4(0U, 0U, 0U, 0U);
        sv0 = 0U;
        bv0 = 0U;
      }
      if (live1) {
        w1 = LoadAffine256NoAlloc(w0_row + w_delta + woff);
        if constexpr (kGrp32) {
          sv1 = __ldg(reinterpret_cast<const std::uint32_t*>(s0_row + s_delta) + g64);
          bv1 = (b0_row != nullptr)
                    ? __ldg(reinterpret_cast<const std::uint32_t*>(b0_row + s_delta) + g64)
                    : 0U;
        } else {
          const std::uint16_t s16 =
              __ldg(reinterpret_cast<const std::uint16_t*>(s0_row + s_delta) + g64);
          const std::uint16_t b16 =
              (b0_row != nullptr)
                  ? __ldg(reinterpret_cast<const std::uint16_t*>(b0_row + s_delta) + g64)
                  : 0U;
          sv1 = static_cast<std::uint32_t>(s16) | (static_cast<std::uint32_t>(b16) << 16U);
          bv1 = 0U;
        }
      } else {
        w1.lo = make_uint4(0U, 0U, 0U, 0U);
        w1.hi = make_uint4(0U, 0U, 0U, 0U);
        sv1 = 0U;
        bv1 = 0U;
      }
    } else {
      w0.lo = make_uint4(0U, 0U, 0U, 0U);
      w0.hi = make_uint4(0U, 0U, 0U, 0U);
      sv0 = 0U;
      bv0 = 0U;
      w1.lo = make_uint4(0U, 0U, 0U, 0U);
      w1.hi = make_uint4(0U, 0U, 0U, 0U);
      sv1 = 0U;
      bv1 = 0U;
    }
  };

  auto stage_x_row = [&](std::uint32_t x_slot, std::uint32_t xr, std::uint32_t xc,
                         std::uint32_t k0) {
    float sx = 0.0f;
    if (xr < a.rows) {
      const std::uint32_t k_idx = k0 + (xc * 8U);
      uint4 xv = make_uint4(0U, 0U, 0U, 0U);
      if (k_idx < p.k) {
        const float* const xp = a.x + (static_cast<std::uint64_t>(xr) * a.x_stride) + k_idx;
        const float4 v0 = *reinterpret_cast<const float4*>(xp);
        const float4 v1 = *reinterpret_cast<const float4*>(xp + 4U);
        xv = make_uint4(PackBf16PairF32(v0.x, v0.y), PackBf16PairF32(v0.z, v0.w),
                        PackBf16PairF32(v1.x, v1.y), PackBf16PairF32(v1.z, v1.w));
        sx = AffineSum8Bf16(xv);
      }
      *reinterpret_cast<uint4*>(&sm.pipe.x[x_slot][xr][xc * 4U]) = xv;
    }
    sx += __shfl_xor_sync(0xFFFFFFFFU, sx, 1);
    sx += __shfl_xor_sync(0xFFFFFFFFU, sx, 2);
    if constexpr (!kGrp32) {
      sx += __shfl_xor_sync(0xFFFFFFFFU, sx, 4);
      if (xr < a.rows && (xc & 7U) == 0U) sm.pipe.x_sum[x_slot][xc >> 3U][xr] = sx;
    } else {
      if (xr < a.rows && (xc & 3U) == 0U) sm.pipe.x_sum[x_slot][xc >> 2U][xr] = sx;
    }
  };

  float acc[kMt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
    for (int l = 0; l < 4; ++l) acc[mt][l] = 0.0f;
  }

  if (st_begin < st_end) {
    AffineVec256 w0_cur, w1_cur;
    std::uint32_t sv0_cur = 0U, bv0_cur = 0U, sv1_cur = 0U, bv1_cur = 0U;
    if constexpr (kDblBufW) {
      load_w(st_begin, w0_cur, w1_cur, sv0_cur, bv0_cur, sv1_cur, bv1_cur);
    }

    for (std::uint32_t st = st_begin; st < st_end; st += st_inc) {
      if constexpr (!kDblBufW) {
        load_w(st, w0_cur, w1_cur, sv0_cur, bv0_cur, sv1_cur, bv1_cur);
      }
      const std::uint32_t k0 = st * 256U;
      const std::uint32_t xs_idx = (kNWarps == 1) ? wk : (st & 1U);
      if constexpr (kNWarps == 1) {
        for (std::uint32_t xr = 0U; xr < a.rows; ++xr) {
          stage_x_row(xs_idx, xr, lane, k0);
        }
        __syncwarp();
      } else {
#pragma unroll
        for (int r0 = 0; r0 < kTileM; r0 += 4) {
          stage_x_row(xs_idx, static_cast<std::uint32_t>(r0) + warp, lane, k0);
        }
        __syncthreads();
      }

      AffineVec256 w0_nxt, w1_nxt;
      std::uint32_t sv0_nxt = 0U, bv0_nxt = 0U, sv1_nxt = 0U, bv1_nxt = 0U;
      if constexpr (kDblBufW) {
        if (st + st_inc < st_end) {
          load_w(st + st_inc, w0_nxt, w1_nxt, sv0_nxt, bv0_nxt, sv1_nxt, bv1_nxt);
        }
      }

#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const std::uint32_t sv0_h = __shfl_sync(0xFFFFFFFFU, sv0_cur, h, 4);
        const std::uint32_t sv1_h = __shfl_sync(0xFFFFFFFFU, sv1_cur, h, 4);
        std::uint32_t bv0_h = 0U;
        std::uint32_t bv1_h = 0U;
        if constexpr (kGrp32) {
          bv0_h = __shfl_sync(0xFFFFFFFFU, bv0_cur, h, 4);
          bv1_h = __shfl_sync(0xFFFFFFFFU, bv1_cur, h, 4);
        }
        auto run_half = [&](int sub, std::uint32_t wa0, std::uint32_t wb0, std::uint32_t wa1,
                            std::uint32_t wb1, std::uint32_t wc0, std::uint32_t wd0,
                            std::uint32_t wc1, std::uint32_t wd1, float (&part)[kMt][4]) {
          {
            const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, wa0, h, 4);
            const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, wb0, h, 4);
            const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, wa1, h, 4);
            const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, wb1, h, 4);
            const std::uint32_t af[4] = {
                AffineUnpackCenterBf16(u0 >> shift), AffineUnpackCenterBf16(v0 >> shift),
                AffineUnpackCenterBf16(u1 >> shift), AffineUnpackCenterBf16(v1 >> shift)};
            const std::uint32_t xoff =
                (static_cast<std::uint32_t>(h) * 32U) + (static_cast<std::uint32_t>(sub) * 16U) + q;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
              const std::uint32_t xr = (static_cast<std::uint32_t>(mt) * 8U) + g;
              const std::uint32_t xb0 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff] : 0U;
              const std::uint32_t xb1 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff + 4U] : 0U;
              Mma<__nv_bfloat16>(part[mt], af, xb0, xb1);
            }
          }
          {
            const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, wc0, h, 4);
            const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, wd0, h, 4);
            const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, wc1, h, 4);
            const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, wd1, h, 4);
            const std::uint32_t af[4] = {
                AffineUnpackCenterBf16(u0 >> shift), AffineUnpackCenterBf16(v0 >> shift),
                AffineUnpackCenterBf16(u1 >> shift), AffineUnpackCenterBf16(v1 >> shift)};
            const std::uint32_t xoff = (static_cast<std::uint32_t>(h) * 32U) +
                                       (static_cast<std::uint32_t>(sub) * 16U) + 8U + q;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
              const std::uint32_t xr = (static_cast<std::uint32_t>(mt) * 8U) + g;
              const std::uint32_t xb0 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff] : 0U;
              const std::uint32_t xb1 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff + 4U] : 0U;
              Mma<__nv_bfloat16>(part[mt], af, xb0, xb1);
            }
          }
        };

        if constexpr (kGrp32) {
          float part0[kMt][4];
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
            for (int l = 0; l < 4; ++l) part0[mt][l] = 0.0f;
          }
          run_half(0, w0_cur.lo.x, w0_cur.lo.y, w1_cur.lo.x, w1_cur.lo.y, w0_cur.lo.z, w0_cur.lo.w,
                   w1_cur.lo.z, w1_cur.lo.w, part0);
          {
            const float s0 = __uint_as_float(sv0_h << 16U);
            const float o0 = fmaf(8.0f, s0, __uint_as_float(bv0_h << 16U));
            const float s1 = __uint_as_float(sv1_h << 16U);
            const float o1 = fmaf(8.0f, s1, __uint_as_float(bv1_h << 16U));
            const int sg = h * 2;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
              const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
              const float sx0 = (t0 < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0] : 0.0f;
              const float sx1 = (t0 + 1U < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0 + 1U] : 0.0f;
              acc[mt][0] = fmaf(s0, part0[mt][0], fmaf(o0, sx0, acc[mt][0]));
              acc[mt][1] = fmaf(s0, part0[mt][1], fmaf(o0, sx1, acc[mt][1]));
              acc[mt][2] = fmaf(s1, part0[mt][2], fmaf(o1, sx0, acc[mt][2]));
              acc[mt][3] = fmaf(s1, part0[mt][3], fmaf(o1, sx1, acc[mt][3]));
            }
          }
          float part1[kMt][4];
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
            for (int l = 0; l < 4; ++l) part1[mt][l] = 0.0f;
          }
          run_half(1, w0_cur.hi.x, w0_cur.hi.y, w1_cur.hi.x, w1_cur.hi.y, w0_cur.hi.z, w0_cur.hi.w,
                   w1_cur.hi.z, w1_cur.hi.w, part1);
          {
            const float s0 = __uint_as_float(sv0_h & ~0xFFFFU);
            const float o0 = fmaf(8.0f, s0, __uint_as_float(bv0_h & ~0xFFFFU));
            const float s1 = __uint_as_float(sv1_h & ~0xFFFFU);
            const float o1 = fmaf(8.0f, s1, __uint_as_float(bv1_h & ~0xFFFFU));
            const int sg = (h * 2) + 1;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
              const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
              const float sx0 = (t0 < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0] : 0.0f;
              const float sx1 = (t0 + 1U < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0 + 1U] : 0.0f;
              acc[mt][0] = fmaf(s0, part1[mt][0], fmaf(o0, sx0, acc[mt][0]));
              acc[mt][1] = fmaf(s0, part1[mt][1], fmaf(o0, sx1, acc[mt][1]));
              acc[mt][2] = fmaf(s1, part1[mt][2], fmaf(o1, sx0, acc[mt][2]));
              acc[mt][3] = fmaf(s1, part1[mt][3], fmaf(o1, sx1, acc[mt][3]));
            }
          }
        } else {
          float part[kMt][4];
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
            for (int l = 0; l < 4; ++l) part[mt][l] = 0.0f;
          }
          run_half(0, w0_cur.lo.x, w0_cur.lo.y, w1_cur.lo.x, w1_cur.lo.y, w0_cur.lo.z, w0_cur.lo.w,
                   w1_cur.lo.z, w1_cur.lo.w, part);
          run_half(1, w0_cur.hi.x, w0_cur.hi.y, w1_cur.hi.x, w1_cur.hi.y, w0_cur.hi.z, w0_cur.hi.w,
                   w1_cur.hi.z, w1_cur.hi.w, part);
          const float s0 = __uint_as_float(sv0_h << 16U);
          const float o0 = fmaf(8.0f, s0, __uint_as_float(sv0_h & ~0xFFFFU));
          const float s1 = __uint_as_float(sv1_h << 16U);
          const float o1 = fmaf(8.0f, s1, __uint_as_float(sv1_h & ~0xFFFFU));
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
            const float sx0 = (t0 < a.rows) ? sm.pipe.x_sum[xs_idx][h][t0] : 0.0f;
            const float sx1 = (t0 + 1U < a.rows) ? sm.pipe.x_sum[xs_idx][h][t0 + 1U] : 0.0f;
            acc[mt][0] = fmaf(s0, part[mt][0], fmaf(o0, sx0, acc[mt][0]));
            acc[mt][1] = fmaf(s0, part[mt][1], fmaf(o0, sx1, acc[mt][1]));
            acc[mt][2] = fmaf(s1, part[mt][2], fmaf(o1, sx0, acc[mt][2]));
            acc[mt][3] = fmaf(s1, part[mt][3], fmaf(o1, sx1, acc[mt][3]));
          }
        }
      }

      if constexpr (kDblBufW) {
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
        sv0_cur = sv0_nxt;
        bv0_cur = bv0_nxt;
        sv1_cur = sv1_nxt;
        bv1_cur = bv1_nxt;
      }
    }
  }
  DecodePdlLc();

  const auto write_out = [&](std::uint32_t r, std::uint32_t t, float val) {
    const std::uint32_t n = n0 + r;
    if (n >= outputs || t >= a.rows) return;
    y_base[(static_cast<std::uint64_t>(t) * y_stride) + n] = val * RowScale(p, first + n);
  };
  if constexpr (kKWarps == 1) {
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
      write_out(g, t0, acc[mt][0]);
      write_out(g, t0 + 1U, acc[mt][1]);
      write_out(g + 8U, t0, acc[mt][2]);
      write_out(g + 8U, t0 + 1U, acc[mt][3]);
    }
  } else {
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
      if (t0 < static_cast<std::uint32_t>(kTileM)) {
        sm.red[wk][t0][g] = acc[mt][0];
        sm.red[wk][t0][g + 8U] = acc[mt][2];
      }
      if (t0 + 1U < static_cast<std::uint32_t>(kTileM)) {
        sm.red[wk][t0 + 1U][g] = acc[mt][1];
        sm.red[wk][t0 + 1U][g + 8U] = acc[mt][3];
      }
    }
    __syncthreads();
    if (wk == 0U) {
      for (std::uint32_t idx = lane; idx < a.rows * 16U; idx += 32U) {
        const std::uint32_t r = idx & 15U;
        const std::uint32_t t = idx >> 4U;
        if (n0 + r >= outputs) continue;
        float v;
        if constexpr (kKWarps == 2) {
          v = sm.red[0][t][r] + sm.red[1][t][r];
        } else {
          v = (sm.red[0][t][r] + sm.red[1][t][r]) + (sm.red[2][t][r] + sm.red[3][t][r]);
        }
        write_out(r, t, v);
      }
    }
  }
#else
  (void)a;
#endif
}

std::uint32_t AffineQmmSplitKCluster(std::uint32_t n_tiles, std::uint32_t total_steps,
                                     const AffineDevice& device) {
  if (device.arch < 90 || device.sms < 1) return 1U;
  if (n_tiles >= static_cast<std::uint32_t>(device.sms)) return 1U;
  if (n_tiles * 4U <= static_cast<std::uint32_t>(device.sms) * 2U && total_steps >= 16U) {
    return 4U;
  }
  if (n_tiles * 2U <= static_cast<std::uint32_t>(device.sms) * 2U && total_steps >= 8U) {
    return 2U;
  }
  return 1U;
}

bool AffineQmmVec256Aligned(const Operand& w, bool grp32) {
  return ((reinterpret_cast<std::uintptr_t>(w.data) & 31U) == 0U) && ((w.row_bytes & 31U) == 0U) &&
         (!grp32 ||
          (((reinterpret_cast<std::uintptr_t>(w.scales) & 3U) == 0U) &&
           ((w.scale_row_bytes & 3U) == 0U) &&
           (w.biases == nullptr || ((reinterpret_cast<std::uintptr_t>(w.biases) & 3U) == 0U))));
}

template <bool kGrp32, bool kBf16Out>
bool TryLaunchAffineQmmSmallMBf16Io(const Args& a, cudaStream_t s) {
  const AffineDevice device = AffineDeviceOf();
  if (!device.mma || a.rows < 1U || a.rows > 16U || a.outputs == 0U || a.w.k <= 512U ||
      (a.w.k & 63U) != 0U || !AffineQmmVec256Aligned(a.w, kGrp32)) {
    return false;
  }
  const std::uint32_t total_steps = ((a.w.k >> 6U) + 3U) >> 2U;
  const bool use_splitk =
      (a.rows <= 8U && total_steps >= 4U) ||
      (device.sms > 0 && Blocks(a.outputs, 64U) < static_cast<std::uint32_t>(device.sms) &&
       a.w.k >= 512U);
  if (use_splitk) {
    const std::uint32_t n_tiles = Blocks(a.outputs, 16U);
    const std::uint32_t cluster = AffineQmmSplitKCluster(n_tiles, total_steps, device);
    const dim3 grid(n_tiles, cluster);
    if (a.rows <= 4U) {
      return AffineLaunch<128U>(AffineQmmVec256Kernel<4, 1, 4, kGrp32, true, kBf16Out, false>, grid,
                                0U, s, cluster, a);
    }
    if (a.rows <= 8U) {
      return AffineLaunch<128U>(AffineQmmVec256Kernel<8, 1, 4, kGrp32, true, kBf16Out, false>, grid,
                                0U, s, cluster, a);
    }
    return AffineLaunch<64U>(AffineQmmVec256Kernel<16, 1, 2, kGrp32, true, kBf16Out, false>, grid,
                             0U, s, cluster, a);
  }
  const dim3 grid(Blocks(a.outputs, 64U));
  if (a.rows <= 4U) {
    return AffineLaunch<128U>(AffineQmmVec256Kernel<4, 4, 1, kGrp32, true, kBf16Out, false>, grid,
                              0U, s, 1U, a);
  }
  if (a.rows <= 8U) {
    return AffineLaunch<128U>(AffineQmmVec256Kernel<8, 4, 1, kGrp32, true, kBf16Out, false>, grid,
                              0U, s, 1U, a);
  }
  return AffineLaunch<128U>(AffineQmmVec256Kernel<16, 4, 1, kGrp32, true, kBf16Out, false>, grid,
                            0U, s, 1U, a);
}

template <bool kGlu>
bool TryLaunchAffineQmmSmallM(const Args& a, Stream stream) {
  const AffineDevice device = AffineDeviceOf();
  if (!device.mma || a.rows < 3U || a.rows > 16U || a.outputs == 0U ||
      a.vector_path != VectorPath::kAutoRows || a.vector_split != 0U || a.vector_cluster != 0U ||
      a.vector_input != 0U || a.vector_mtile != 0U || !a.bf16_input_truncation ||
      a.order != nullptr || a.x == nullptr || (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U ||
      (a.x_stride & 3U) != 0U) {
    return false;
  }
  if (!AffineBf16OffsetM1WeightFits4(a.w)) return false;
  const bool grp32 = (a.w.group == 32U);
  if (!AffineQmmVec256Aligned(a.w, grp32)) return false;
  if constexpr (kGlu) {
    if (!AffineBf16OffsetM1WeightFits4(a.w2) || a.w2.k != a.w.k || a.w2.group != a.w.group ||
        a.order2 != nullptr || (a.x2 != nullptr && a.x2 != a.x) ||
        !AffineQmmVec256Aligned(a.w2, grp32)) {
      return false;
    }
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint32_t total_steps = ((a.w.k >> 6U) + 3U) >> 2U;
  const std::uint32_t n64 = Blocks(a.outputs, 64U);
  const bool use_splitk = kGlu || (a.rows <= 8U && total_steps >= 4U) ||
                          (device.sms > 0 && n64 < static_cast<std::uint32_t>(device.sms) &&
                           (total_steps >= 2U || a.w.k >= 4096U || (n64 <= 16U && a.w.k >= 2048U)));
  if (use_splitk) {
    const std::uint32_t n_tiles = Blocks(a.outputs, 16U);
    const std::uint32_t cluster = AffineQmmSplitKCluster(n_tiles, total_steps, device);
    const dim3 grid(n_tiles, cluster);
    if (a.rows <= 4U) {
      return grp32 ? AffineLaunch<128U>(AffineQmmVec256Kernel<4, 1, 4, true, false, false, kGlu>,
                                        grid, 0U, s, cluster, a)
                   : AffineLaunch<128U>(AffineQmmVec256Kernel<4, 1, 4, false, false, false, kGlu>,
                                        grid, 0U, s, cluster, a);
    }
    if (a.rows <= 8U) {
      return grp32 ? AffineLaunch<128U>(AffineQmmVec256Kernel<8, 1, 4, true, false, false, kGlu>,
                                        grid, 0U, s, cluster, a)
                   : AffineLaunch<128U>(AffineQmmVec256Kernel<8, 1, 4, false, false, false, kGlu>,
                                        grid, 0U, s, cluster, a);
    }
    return grp32 ? AffineLaunch<64U>(AffineQmmVec256Kernel<16, 1, 2, true, false, false, kGlu>,
                                     grid, 0U, s, cluster, a)
                 : AffineLaunch<64U>(AffineQmmVec256Kernel<16, 1, 2, false, false, false, kGlu>,
                                     grid, 0U, s, cluster, a);
  }
  const dim3 grid(n64);
  if (a.rows <= 4U) {
    return grp32 ? AffineLaunch<128U>(AffineQmmVec256Kernel<4, 4, 1, true, false, false, false>,
                                      grid, 0U, s, 1U, a)
                 : AffineLaunch<128U>(AffineQmmVec256Kernel<4, 4, 1, false, false, false, false>,
                                      grid, 0U, s, 1U, a);
  }
  if (a.rows <= 8U) {
    return grp32 ? AffineLaunch<128U>(AffineQmmVec256Kernel<8, 4, 1, true, false, false, false>,
                                      grid, 0U, s, 1U, a)
                 : AffineLaunch<128U>(AffineQmmVec256Kernel<8, 4, 1, false, false, false, false>,
                                      grid, 0U, s, 1U, a);
  }
  return grp32 ? AffineLaunch<128U>(AffineQmmVec256Kernel<16, 4, 1, true, false, false, false>,
                                    grid, 0U, s, 1U, a)
               : AffineLaunch<128U>(AffineQmmVec256Kernel<16, 4, 1, false, false, false, false>,
                                    grid, 0U, s, 1U, a);
}

bool TryLaunchAffineQmmSmallMMulti(const MultiArgs& a, const AffineDevice& device, cudaStream_t s) {
  if (!device.mma || a.rows < 3U || a.rows > 16U || a.permuted || !a.bf16_input_truncation ||
      a.x == nullptr || (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U ||
      (a.x_stride & 3U) != 0U) {
    return false;
  }
  const std::uint32_t grp = a.w[0].group;
  const bool grp32 = (grp == 32U);
  const bool splitk_m8 = (a.rows <= 8U && a.w[0].k >= 1024U);
  const std::uint32_t tile_n = splitk_m8 ? 16U : 64U;
  std::uint32_t total_tiles = 0U;
  std::uint64_t total_codes = 0U;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!AffineBf16OffsetM1WeightFits4(a.w[i]) || a.w[i].k != a.w[0].k || a.w[i].group != grp ||
        a.outputs[i] == 0U || !AffineQmmVec256Aligned(a.w[i], grp32)) {
      return false;
    }
    total_tiles += (a.outputs[i] + tile_n - 1U) / tile_n;
    total_codes += (static_cast<std::uint64_t>(a.outputs[i]) * a.w[0].k) / 2U;
  }
  if (total_tiles == 0U) return false;
  if (a.rows > 4U && total_codes < AffineL2WorkingSetBytes(device)) return false;
  if (splitk_m8) {
    if (a.rows <= 4U) {
      return grp32 ? AffineLaunch<128U>(AffineQmmVec256MultiKernel<4, 1, 4, true>,
                                        dim3(total_tiles), 0U, s, 1U, a)
                   : AffineLaunch<64U>(AffineQmmVec256MultiKernel<4, 1, 2, false>,
                                       dim3(total_tiles), 0U, s, 1U, a);
    }
    return grp32 ? AffineLaunch<128U>(AffineQmmVec256MultiKernel<8, 1, 4, true>, dim3(total_tiles),
                                      0U, s, 1U, a)
                 : AffineLaunch<64U>(AffineQmmVec256MultiKernel<8, 1, 2, false>, dim3(total_tiles),
                                     0U, s, 1U, a);
  }
  if (a.rows <= 4U) {
    return grp32 ? AffineLaunch<128U>(AffineQmmVec256MultiKernel<4, 4, 1, true>, dim3(total_tiles),
                                      0U, s, 1U, a)
                 : AffineLaunch<128U>(AffineQmmVec256MultiKernel<4, 4, 1, false>, dim3(total_tiles),
                                      0U, s, 1U, a);
  }
  if (a.rows <= 8U) {
    return grp32 ? AffineLaunch<128U>(AffineQmmVec256MultiKernel<8, 4, 1, true>, dim3(total_tiles),
                                      0U, s, 1U, a)
                 : AffineLaunch<128U>(AffineQmmVec256MultiKernel<8, 4, 1, false>, dim3(total_tiles),
                                      0U, s, 1U, a);
  }
  return grp32 ? AffineLaunch<128U>(AffineQmmVec256MultiKernel<16, 4, 1, true>, dim3(total_tiles),
                                    0U, s, 1U, a)
               : AffineLaunch<128U>(AffineQmmVec256MultiKernel<16, 4, 1, false>, dim3(total_tiles),
                                    0U, s, 1U, a);
}

// GGML's CUDA Sigmoid(g) = 1 / (1 + expf(-g)) as llmp_fused.cu compiles it
// under -use_fast_math (mul.ftz by -log2(e), ex2.approx.ftz, add.ftz,
// rcp.approx.ftz), matching HcMixBf16Kernel bit-for-bit at 4 instructions.
__device__ __forceinline__ float GgmlFastSigmoid(float g) {
  float t, e, d, s;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(s) : "f"(d));
  return s;
}

// W13B: Fused 4-bit bias-mode BF16-scale affine hc_up + 4-stream HcMixBf16 epilogue.
// Each 128x128x64 (2-stage, 2 CTAs/SM) CTA tiles 32 output columns c0..c0+31 across
// all 4 HC streams simultaneously (128 weight rows = kBN). Within each warp wn (0..3),
// nt = 0..3 holds the exact same 8 columns c0 + wn*8 + 0..7 for streams k = 0..3, so
// every thread has all 4 stream gate accumulators in registers with zero shuffles and
// zero gate DRAM traffic.
template <int kBM, int kBN, int kStages, bool kBf16Out>
__global__ void __launch_bounds__(kAfDenseThreads, (kBM == 128 && kStages == 2) ? 2 : 1)
    AffineDensePipeHcMixKernel(const Args a, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kMt = (kBM / 2) / 16;  // 4 (64 rows/warp)
  constexpr int kNt = (kBN / 4) / 8;   // 4 (one 8-col tile per HC stream k = 0..3)
  static_assert(kNt == 4, "AffineDensePipeHcMixKernel requires 4 HC streams");
  extern __shared__ __align__(16) std::uint8_t dense_smem[];
  auto* const as_base = reinterpret_cast<__nv_bfloat16*>(dense_smem);
  std::uint8_t* const b_codes_base =
      dense_smem + (kStages * kBM * kAfDenseBK * sizeof(__nv_bfloat16));
  auto* const b_sb_base =
      reinterpret_cast<uint2*>(b_codes_base + (kStages * kBN * kAfDenseCodeStride));
  const auto as_stage = [&](int stage) -> __nv_bfloat16* {
    return as_base + (stage * kBM * kAfDenseBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return b_codes_base + (stage * kBN * kAfDenseCodeStride);
  };
  const auto sb_stage = [&](int stage) -> uint2* { return b_sb_base + (stage * kBN); };

  const Operand& w = a.w;
  const std::uint32_t width = a.outputs;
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
  const std::uint32_t c0 = tile_n * 32U;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;  // 0..1
  const std::uint32_t wn = warp_id & 3U;   // 0..3
  const std::uint32_t g = lane >> 2U;      // 0..7
  const std::uint32_t q = lane & 3U;       // 0..3

  const std::uint32_t steps = w.k / kAfDenseBK;
  const bool grp32 = (w.group == 32U);
  const bool grp128 = (w.group == 128U);

  // B loader: 2 threads/row (br = tid >> 1, half = tid & 1).
  // br layout within the CTA: warp_n = br >> 5 (0..3), stream_k = (br >> 3) & 3 (0..3),
  // sub_c = br & 7 (0..7). Thus warp wn's nt = 0..3 hold streams k = 0..3 for the same 8 cols.
  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const std::uint32_t wn_br = br >> 5U;
  const std::uint32_t stream_k = (br >> 3U) & 3U;
  const std::uint32_t c_col_b = c0 + (wn_br * 8U) + (br & 7U);
  const bool b_live = c_col_b < width;
  const std::uint32_t b_row = a.first + (b_live ? ((stream_k * width) + c_col_b) : 0U);
  const bool b_aligned16 =
      ((reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U) && ((w.row_bytes & 15U) == 0U);
  const std::uint8_t* const b_row_data = w.data + (static_cast<std::uint64_t>(b_row) * w.row_bytes);
  const std::uint64_t b_scale_row =
      static_cast<std::uint64_t>(b_row) * static_cast<std::uint64_t>(w.scale_row_bytes);

  const std::uint32_t arow0 = tid >> 3U;
  const std::uint32_t acol8 = tid & 7U;
  const auto* const x_bf16 = static_cast<const __nv_bfloat16*>(a.x_bf16);
  const bool a_full = (m0 + static_cast<std::uint32_t>(kBM)) <= a.rows;
  const __nv_bfloat16* const a_bf16_base =
      x_bf16 + (static_cast<std::uint64_t>(m0 + arow0) * a.x_stride) + (acol8 * 8U);
  const std::uint64_t a_stride32 = static_cast<std::uint64_t>(32U) * a.x_stride;

  const std::uint8_t* const sb_ptr = (half == 0U) ? w.scales : w.biases;
  const bool sb_vec8 =
      (w.group == 128U || w.group == 64U || w.group == 32U) && ((w.scale_row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(w.scales) & 15U) == 0U) &&
      (w.biases == nullptr || ((reinterpret_cast<std::uintptr_t>(w.biases) & 15U) == 0U));
  uint4 sb_cache = make_uint4(0U, 0U, 0U, 0U);

  auto issue_async = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kAfDenseBK;
    const std::uint32_t swz_half = half ^ ((br >> 2U) & 1U);
    std::uint8_t* const b_dst = bc_stage(stage) + (br * kAfDenseCodeStride) + (swz_half * 16U);
    if (b_live) {
      const std::uint8_t* const b_src = b_row_data + (st * 32U) + (half * 16U);
      if (b_aligned16) {
        CpAsync16(b_dst, b_src);
      } else {
        const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b_src));
        const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
        *reinterpret_cast<uint2*>(b_dst) = lo;
        *reinterpret_cast<uint2*>(b_dst + 8U) = hi;
      }
    } else {
      *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
    }
    __nv_bfloat16* const a_stage = as_stage(stage);
    constexpr int kARows = kBM / 32;
    const __nv_bfloat16* a_src = a_bf16_base + k0;
    if (a_full) {
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
        const std::uint32_t s_c8 = acol8 ^ (r & 7U);
        CpAsync16(a_stage + (r * kAfDenseBK) + (s_c8 * 8U), a_src);
        a_src += a_stride32;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
        const std::uint32_t s_c8 = acol8 ^ (r & 7U);
        __nv_bfloat16* const a_dst = a_stage + (r * kAfDenseBK) + (s_c8 * 8U);
        if (m0 + r < a.rows) {
          CpAsync16(a_dst, a_src);
        } else {
          *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
        }
        a_src += a_stride32;
      }
    }
    CpAsyncCommit();
    if (b_live && sb_ptr != nullptr) {
      const bool vec8_ok = sb_vec8 && (grp32    ? (((st & ~3U) + 4U) <= steps)
                                       : grp128 ? ((((st >> 1U) & ~7U) + 8U) <= (steps >> 1U))
                                                : (((st & ~7U) + 8U) <= steps));
      if (vec8_ok) {
        const std::uint32_t reload = grp32 ? (st & 3U) : (grp128 ? (st & 15U) : (st & 7U));
        if (reload == 0U) {
          const std::uint64_t at =
              b_scale_row +
              (static_cast<std::uint64_t>(grp32 ? (st * 2U) : (grp128 ? (st >> 1U) : st)) * 2U);
          sb_cache = __ldg(reinterpret_cast<const uint4*>(sb_ptr + at));
        }
      }
    }
  };

  auto commit_sb = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kAfDenseBK;
    uint2* const sb_dst = sb_stage(stage);
    std::uint32_t packed = 0U;
    if (b_live && sb_ptr != nullptr) {
      const bool vec8_ok = sb_vec8 && (grp32    ? (((st & ~3U) + 4U) <= steps)
                                       : grp128 ? ((((st >> 1U) & ~7U) + 8U) <= (steps >> 1U))
                                                : (((st & ~7U) + 8U) <= steps));
      if (vec8_ok) {
        if (grp32) {
          const std::uint32_t widx = st & 3U;
          packed = (widx == 0U)   ? sb_cache.x
                   : (widx == 1U) ? sb_cache.y
                   : (widx == 2U) ? sb_cache.z
                                  : sb_cache.w;
        } else {
          const std::uint32_t idx = grp128 ? ((st >> 1U) & 7U) : (st & 7U);
          const std::uint32_t widx = idx >> 1U;
          const std::uint32_t sw = (widx == 0U)   ? sb_cache.x
                                   : (widx == 1U) ? sb_cache.y
                                   : (widx == 2U) ? sb_cache.z
                                                  : sb_cache.w;
          packed = SplatBf16Half(sw, (idx & 1U) != 0U);
        }
      } else if (grp32) {
        const std::uint32_t g0 = k0 / 32U;
        const std::uint64_t at0 = b_scale_row + (static_cast<std::uint64_t>(g0) * 2U);
        const std::uint32_t v0 = AffineScalarBits(sb_ptr + at0, 2U);
        const std::uint32_t v1 = AffineScalarBits(sb_ptr + at0 + 2U, 2U);
        packed = v0 | (v1 << 16U);
      } else {
        const std::uint32_t grp = k0 / w.group;
        const std::uint64_t at = b_scale_row + (static_cast<std::uint64_t>(grp) * 2U);
        const std::uint32_t v0 = AffineScalarBits(sb_ptr + at, 2U);
        packed = v0 | (v0 << 16U);
      }
    }
    reinterpret_cast<std::uint32_t*>(sb_dst)[(br * 2U) + half] = packed;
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
      issue_async(static_cast<std::uint32_t>(s), s);
      commit_sb(static_cast<std::uint32_t>(s), s);
    } else {
      CpAsyncCommit();
    }
  }

  const std::uint32_t row_b_base = (wn * static_cast<std::uint32_t>(kBN / 4)) + g;
  const std::uint32_t b_swz = (g & 4U) << 2U;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_r7 = lane & 7U;
  const std::uint32_t lane_c8 = lane >> 4U;

  for (std::uint32_t st = 0; st < steps; ++st) {
    CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    const int nxt_stage = static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages));
    if (nxt_st < steps) {
      issue_async(nxt_st, nxt_stage);
    } else {
      CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const __nv_bfloat16* const a_cur = as_stage(cur);
    const std::uint8_t* const bc_cur = bc_stage(cur);
    const uint2* const sb_cur = sb_stage(cur);

    uint2 sb_raw[kNt];
    uint2 sb[kNt];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      sb_raw[nt] = sb_cur[row_b_base + (static_cast<std::uint32_t>(nt) * 8U)];
      sb[nt] =
          grp32 ? make_uint2(SplatBf16Half(sb_raw[nt].x, false), SplatBf16Half(sb_raw[nt].y, false))
                : sb_raw[nt];
    }

    std::uint32_t af[2][4];
    {
      const std::uint32_t s_c8_0 = lane_c8 ^ lane_r7;
      LdMatrix4(af[0], a_cur + (a_row_base * kAfDenseBK) + (s_c8_0 * 8U));
    }

#pragma unroll
    for (int kk = 0; kk < kAfDenseBK; kk += 16) {
      if (grp32 && kk == 32) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          sb[nt] = make_uint2(SplatBf16Half(sb_raw[nt].x, true), SplatBf16Half(sb_raw[nt].y, true));
        }
      }
      const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
      const std::uint32_t s_c8_nxt =
          ((static_cast<std::uint32_t>(kk + 16) >> 3U) + lane_c8) ^ lane_r7;
      const std::uint32_t boff = ((static_cast<std::uint32_t>(kk) >> 1U) + q) ^ b_swz;
      std::uint32_t b0[kNt];
      std::uint32_t b1[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t bidx =
            ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kAfDenseCodeStride) + boff;
        const std::uint32_t p0 = bc_cur[bidx];
        const std::uint32_t p1 = bc_cur[bidx + 4U];
        b0[nt] = AffineDecodePairBf16(p0, sb[nt].x, sb[nt].y);
        b1[nt] = AffineDecodePairBf16(p1, sb[nt].x, sb[nt].y);
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          LdMatrix4(af[(mt + 1) & 1],
                    a_cur +
                        ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kAfDenseBK) +
                        (s_c8 * 8U));
        } else if (kk + 16 < kAfDenseBK) {
          LdMatrix4(af[(mt + 1) & 1], a_cur + (a_row_base * kAfDenseBK) + (s_c8_nxt * 8U));
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          Mma<__nv_bfloat16>(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
        }
      }
    }

    if (nxt_st < steps) {
      commit_sb(nxt_st, nxt_stage);
    }
  }
  CpAsyncWait<0>();
  __syncthreads();

  // Epilogue: 100% bit-identical to AffineDensePipeKernel(kBf16Out=true) + HcMixBf16Kernel.
  // Stage BF16 gate pairs through dense_smem (kBM * 4 * 16 * 4 = 32768 B <= 43008 B) so
  // each warp reads xn_bf16 and writes y_bf16 in contiguous 64-byte row bursts (8 threads x 8B)
  // instead of 16-byte strided fragments (2x DRAM sector efficiency on 168 MB xn_bf16 + 42 MB y).
  auto* const gate_smem = reinterpret_cast<std::uint32_t*>(dense_smem);
  const std::uint32_t col_pair = (wn * 4U) + q;  // 0..15 (each holds 2 BF16 cols)
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const std::uint32_t lr0 =
        (wm * static_cast<std::uint32_t>(kBM / 2)) + (static_cast<std::uint32_t>(mt) * 16U) + g;
    const std::uint32_t lr1 = lr0 + 8U;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      gate_smem[((lr0 * 4U) + static_cast<std::uint32_t>(k)) * 16U + col_pair] =
          PackBf16PairF32(c[mt][k][0], c[mt][k][1]);
      gate_smem[((lr1 * 4U) + static_cast<std::uint32_t>(k)) * 16U + col_pair] =
          PackBf16PairF32(c[mt][k][2], c[mt][k][3]);
    }
  }
  __syncthreads();

  const std::uint32_t col_chunk = tid & 7U;     // 0..7 (4 cols/thread -> 32 cols = 64B/row)
  const std::uint32_t row_in_pass = tid >> 3U;  // 0..31
  const std::uint32_t col = c0 + (col_chunk * 4U);
  if (col < width) {
    const auto* const xn_bf16 = static_cast<const __nv_bfloat16*>(a.hc_normed);
    const bool full4 = (col + 3U < width) &&
                       ((reinterpret_cast<std::uintptr_t>(xn_bf16) & 7U) == 0U) &&
                       ((width & 3U) == 0U);
    const bool y_aligned = kBf16Out ? (((reinterpret_cast<std::uintptr_t>(a.y_bf16) & 7U) == 0U) &&
                                       ((a.y_stride & 3U) == 0U))
                                    : (((reinterpret_cast<std::uintptr_t>(a.y) & 15U) == 0U) &&
                                       ((a.y_stride & 3U) == 0U));
#pragma unroll
    for (int pass = 0; pass < kBM / 32; ++pass) {
      const std::uint32_t lr = (static_cast<std::uint32_t>(pass) * 32U) + row_in_pass;
      const std::uint32_t row = m0 + lr;
      if (row >= a.rows) continue;
      const std::uint64_t xn_base = (static_cast<std::uint64_t>(row) * 4ULL * width) + col;
      if (full4) {
        uint2 xn_raw[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          xn_raw[k] = __ldcs(reinterpret_cast<const uint2*>(
              xn_bf16 + xn_base + (static_cast<std::uint64_t>(k) * width)));
        }
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const std::uint32_t g_off =
              ((lr * 4U) + static_cast<std::uint32_t>(k)) * 16U + (col_chunk * 2U);
          const std::uint32_t g01 = gate_smem[g_off];
          const std::uint32_t g23 = gate_smem[g_off + 1U];
          __nv_bfloat162 gb01, gb23, nb01, nb23;
          std::memcpy(&gb01, &g01, sizeof(gb01));
          std::memcpy(&gb23, &g23, sizeof(gb23));
          std::memcpy(&nb01, &xn_raw[k].x, sizeof(nb01));
          std::memcpy(&nb23, &xn_raw[k].y, sizeof(nb23));
          const float2 gf01 = __bfloat1622float2(gb01);
          const float2 gf23 = __bfloat1622float2(gb23);
          const float2 nf01 = __bfloat1622float2(nb01);
          const float2 nf23 = __bfloat1622float2(nb23);
          acc0 = fmaf(nf01.x, GgmlFastSigmoid(gf01.x), acc0);
          acc1 = fmaf(nf01.y, GgmlFastSigmoid(gf01.y), acc1);
          acc2 = fmaf(nf23.x, GgmlFastSigmoid(gf23.x), acc2);
          acc3 = fmaf(nf23.y, GgmlFastSigmoid(gf23.y), acc3);
        }
        acc0 *= 0.25f;
        acc1 *= 0.25f;
        acc2 *= 0.25f;
        acc3 *= 0.25f;
        if constexpr (kBf16Out) {
          auto* const dst = static_cast<__nv_bfloat16*>(a.y_bf16) +
                            (static_cast<std::uint64_t>(row) * a.y_stride) + col;
          if (y_aligned) {
            const uint2 out_v =
                make_uint2(PackBf16PairF32(acc0, acc1), PackBf16PairF32(acc2, acc3));
            __stcs(reinterpret_cast<uint2*>(dst), out_v);
          } else {
            dst[0] = FromFloat<__nv_bfloat16>(acc0);
            dst[1] = FromFloat<__nv_bfloat16>(acc1);
            dst[2] = FromFloat<__nv_bfloat16>(acc2);
            dst[3] = FromFloat<__nv_bfloat16>(acc3);
          }
        } else {
          float* const dst = a.y + (static_cast<std::uint64_t>(row) * a.y_stride) + col;
          const float4 out_v = make_float4(acc0, acc1, acc2, acc3);
          if (y_aligned) {
            __stcs(reinterpret_cast<float4*>(dst), out_v);
          } else {
            dst[0] = acc0;
            dst[1] = acc1;
            dst[2] = acc2;
            dst[3] = acc3;
          }
        }
      } else {
        for (std::uint32_t j = 0U; j < 4U && (col + j) < width; ++j) {
          float acc = 0.0f;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const std::uint32_t g_pair =
                gate_smem[((lr * 4U) + static_cast<std::uint32_t>(k)) * 16U + (col_chunk * 2U) +
                          (j >> 1U)];
            const std::uint16_t g16 =
                static_cast<std::uint16_t>((j & 1U) != 0U ? (g_pair >> 16U) : (g_pair & 0xFFFFU));
            __nv_bfloat16 gb;
            std::memcpy(&gb, &g16, sizeof(gb));
            const float gf = __bfloat162float(gb);
            const float nf = __bfloat162float(
                __ldg(xn_bf16 + xn_base + (static_cast<std::uint64_t>(k) * width) + j));
            acc = fmaf(nf, GgmlFastSigmoid(gf), acc);
          }
          acc *= 0.25f;
          if constexpr (kBf16Out) {
            static_cast<__nv_bfloat16*>(
                a.y_bf16)[(static_cast<std::uint64_t>(row) * a.y_stride) + col + j] =
                FromFloat<__nv_bfloat16>(acc);
          } else {
            a.y[(static_cast<std::uint64_t>(row) * a.y_stride) + col + j] = acc;
          }
        }
      }
    }
  }
#else
  (void)a;
  (void)l2_group;
#endif
}

__device__ __forceinline__ std::uint32_t AffineDecodePairF16Zp(std::uint32_t byte_val,
                                                               std::uint32_t s2_bits,
                                                               std::uint32_t ctr2_bits) {
  constexpr std::uint32_t kMagic = Element2<__half>::kMagic;  // 1024.0 in each F16 (ULP = 1.0)
  const std::uint32_t m_bits = (((byte_val | (byte_val << 12U)) & 0x000F000FU) | kMagic);
  __half2 m, ctr, s2;
  memcpy(&m, &m_bits, 4);
  memcpy(&ctr, &ctr2_bits, 4);
  memcpy(&s2, &s2_bits, 4);
  const __half2 r = __hmul2(__hsub2(m, ctr), s2);
  std::uint32_t out = 0U;
  memcpy(&out, &r, 4);
  return out;
}

template <int kBM, int kBN, int kStages, bool kDistinctX = false>
constexpr std::uint32_t AffineDensePipeF16ZpSharedBytes() {
  constexpr int kAInputs = kDistinctX ? 2 : 1;
  return static_cast<std::uint32_t>((kStages * kAInputs * kBM * kAfDenseBK * sizeof(__half)) +
                                    (kStages * kBN * kAfDenseCodeStride) +
                                    (kStages * kBN * sizeof(uint2)));
}

template <int kBM, int kBN, int kStages, bool kGlu = false, bool kDistinctX = false>
__global__ void __launch_bounds__(kAfDenseThreads,
                                  (kBM == 128 && kStages == 2 && !kDistinctX) ? 2 : 1)
    AffineDensePipeF16ZpKernel(const Args a, const std::uint32_t group_shift,
                               const std::uint64_t zero_row, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(!kDistinctX || kGlu);
  constexpr int kMt = (kBM / 2) / 16;
  constexpr int kNt = (kBN / 4) / 8;
  constexpr int kAInputs = kDistinctX ? 2 : 1;
  extern __shared__ __align__(16) std::uint8_t dense_smem[];
  auto* const as_base = reinterpret_cast<__half*>(dense_smem);
  std::uint8_t* const b_codes_base =
      dense_smem + (kStages * kAInputs * kBM * kAfDenseBK * sizeof(__half));
  auto* const b_sb_base =
      reinterpret_cast<uint2*>(b_codes_base + (kStages * kBN * kAfDenseCodeStride));
  const auto as_stage = [&](int stage, int xin = 0) -> __half* {
    return as_base + (((stage * kAInputs) + xin) * kBM * kAfDenseBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return b_codes_base + (stage * kBN * kAfDenseCodeStride);
  };
  const auto sb_stage = [&](int stage) -> uint2* { return b_sb_base + (stage * kBN); };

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
  const std::uint32_t wm = warp_id >> 2U;
  const std::uint32_t wn = warp_id & 3U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t steps = w.k / kAfDenseBK;
  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const bool b_up = kGlu && ((br & 16U) != 0U);
  const std::uint32_t bn = kGlu ? (n0 + ((br >> 5U) * 16U) + (br & 15U)) : (n0 + br);
  const bool b_live = bn < a.outputs;
  const Operand& bw = b_up ? a.w2 : a.w;
  const bool b_aligned16 =
      ((reinterpret_cast<std::uintptr_t>(bw.data) & 15U) == 0U) && ((bw.row_bytes & 15U) == 0U);
  const std::uint32_t b_row = (b_up ? a.first2 : a.first) + (b_live ? bn : 0U);
  const std::uint8_t* const b_row_data =
      bw.data + (static_cast<std::uint64_t>(b_row) * bw.row_bytes);
  const std::uint8_t* const b_scale_ptr =
      bw.scales +
      (static_cast<std::uint64_t>(b_row) * static_cast<std::uint64_t>(bw.scale_row_bytes));
  const std::uint8_t* const b_zp_ptr =
      bw.biases != nullptr ? (bw.biases + (static_cast<std::uint64_t>(b_row) * zero_row)) : nullptr;

  const std::uint32_t arow0 = tid >> 3U;
  const std::uint32_t acol8 = tid & 7U;
  const auto* const x_f16 = static_cast<const __half*>(a.x_bf16);
  const auto* const x2_f16 = reinterpret_cast<const __half*>(a.x2);
  const bool a_full = (m0 + static_cast<std::uint32_t>(kBM)) <= a.rows;
  const __half* const a_f16_base =
      x_f16 + (static_cast<std::uint64_t>(m0 + arow0) * a.x_stride) + (acol8 * 8U);
  const __half* const a2_f16_base =
      kDistinctX ? (x2_f16 + (static_cast<std::uint64_t>(m0 + arow0) * a.x_stride) + (acol8 * 8U))
                 : nullptr;
  const std::uint64_t a_stride32 = static_cast<std::uint64_t>(32U) * a.x_stride;

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kAfDenseBK;
    const std::uint32_t swz_half = half ^ ((br >> 2U) & 1U);
    std::uint8_t* const b_dst = bc_stage(stage) + (br * kAfDenseCodeStride) + (swz_half * 16U);
    if (b_live) {
      const std::uint8_t* const b_src = b_row_data + (st * 32U) + (half * 16U);
      if (b_aligned16) {
        CpAsync16(b_dst, b_src);
      } else {
        const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b_src));
        const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
        *reinterpret_cast<uint2*>(b_dst) = lo;
        *reinterpret_cast<uint2*>(b_dst + 8U) = hi;
      }
    } else {
      *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
    }
    auto load_a_tile = [&](int xin, const __half* base_ptr) {
      __half* const a_stage = as_stage(stage, xin);
      constexpr int kARows = kBM / 32;
      const __half* a_src = base_ptr + k0;
      if (a_full) {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          CpAsync16(a_stage + (r * kAfDenseBK) + (s_c8 * 8U), a_src);
          a_src += a_stride32;
        }
      } else {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          __half* const a_dst = a_stage + (r * kAfDenseBK) + (s_c8 * 8U);
          if (m0 + r < a.rows) {
            CpAsync16(a_dst, a_src);
          } else {
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
          }
          a_src += a_stride32;
        }
      }
    };
    load_a_tile(0, a_f16_base);
    if constexpr (kDistinctX) {
      load_a_tile(1, a2_f16_base);
    }
    CpAsyncCommit();
    if (half == 0U) {
      uint2* const sb_dst = sb_stage(stage);
      if (b_live) {
        const std::uint32_t grp = k0 >> group_shift;
        const std::uint32_t s_bits =
            __ldg(reinterpret_cast<const unsigned short*>(b_scale_ptr + (grp * 2U)));
        std::uint32_t z = 8U;
        if (b_zp_ptr != nullptr) {
          const std::uint32_t zb = __ldg(b_zp_ptr + (grp >> 1U));
          z = (grp & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U);
        }
        constexpr std::uint32_t kMagic = Element2<__half>::kMagic;
        sb_dst[br] = make_uint2(s_bits | (s_bits << 16U), kMagic | z | (z << 16U));
      } else {
        sb_dst[br] = make_uint2(0U, 0x64006400U);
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

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_loads(static_cast<std::uint32_t>(s), s);
    } else {
      CpAsyncCommit();
    }
  }

  const std::uint32_t row_b_base = (wn * static_cast<std::uint32_t>(kBN / 4)) + g;
  const std::uint32_t b_swz = (g & 4U) << 2U;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_r7 = lane & 7U;
  const std::uint32_t lane_c8 = lane >> 4U;

  for (std::uint32_t st = 0; st < steps; ++st) {
    CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    if (nxt_st < steps) {
      issue_loads(nxt_st, static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages)));
    } else {
      CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const __half* const a_cur = as_stage(cur, 0);
    const __half* const a2_cur = kDistinctX ? as_stage(cur, 1) : nullptr;
    const std::uint8_t* const bc_cur = bc_stage(cur);
    const uint2* const sb_cur = sb_stage(cur);

    uint2 sb[kNt];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      sb[nt] = sb_cur[row_b_base + (static_cast<std::uint32_t>(nt) * 8U)];
    }

#pragma unroll
    for (int kk = 0; kk < kAfDenseBK; kk += 16) {
      const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
      std::uint32_t af[2][4];
      std::uint32_t af2[2][4];
      LdMatrix4(af[0], a_cur + (a_row_base * kAfDenseBK) + (s_c8 * 8U));
      if constexpr (kDistinctX) {
        LdMatrix4(af2[0], a2_cur + (a_row_base * kAfDenseBK) + (s_c8 * 8U));
      }
      const std::uint32_t boff = ((static_cast<std::uint32_t>(kk) >> 1U) + q) ^ b_swz;
      std::uint32_t b0[kNt];
      std::uint32_t b1[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t bidx =
            ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kAfDenseCodeStride) + boff;
        b0[nt] = AffineDecodePairF16Zp(bc_cur[bidx], sb[nt].x, sb[nt].y);
        b1[nt] = AffineDecodePairF16Zp(bc_cur[bidx + 4U], sb[nt].x, sb[nt].y);
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          const std::uint32_t a_off =
              ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kAfDenseBK) +
              (s_c8 * 8U);
          LdMatrix4(af[(mt + 1) & 1], a_cur + a_off);
          if constexpr (kDistinctX) {
            LdMatrix4(af2[(mt + 1) & 1], a2_cur + a_off);
          }
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          if constexpr (kDistinctX) {
            Mma<__half>(c[mt][nt], (nt < kNt / 2) ? af[mt & 1] : af2[mt & 1], b0[nt], b1[nt]);
          } else {
            Mma<__half>(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
          }
        }
      }
    }
  }
  CpAsyncWait<0>();
  __syncthreads();

  auto store_pair = [&](std::uint32_t row, std::uint32_t col, float v0, float v1) {
    if (row >= a.rows || col >= a.outputs) return;
    float* const dst = a.y + (static_cast<std::uint64_t>(row) * a.y_stride) + col;
    if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
      if (a.rows >= 512U) {
        __stcs(reinterpret_cast<float2*>(dst), make_float2(v0, v1));
      } else {
        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
      }
    } else {
      dst[0] = v0;
      if (col + 1U < a.outputs) dst[1] = v1;
    }
  };
  if constexpr (kGlu) {
#pragma unroll
    for (int nt = 0; nt < kNt / 2; ++nt) {
      const std::uint32_t col = n0 + (wn * static_cast<std::uint32_t>(kBN / 8)) +
                                (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
      const float rsg0 = (col < a.outputs) ? RowScale(a.w, a.first + col) : 1.0f;
      const float rsg1 = (col + 1U < a.outputs) ? RowScale(a.w, a.first + col + 1U) : 1.0f;
      const float rsu0 = (col < a.outputs) ? RowScale(a.w2, a.first2 + col) : 1.0f;
      const float rsu1 = (col + 1U < a.outputs) ? RowScale(a.w2, a.first2 + col + 1U) : 1.0f;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                                 (static_cast<std::uint32_t>(mt) * 16U) + g;
        store_pair(r0, col, GgmlFastSwiGlu(c[mt][nt][0] * rsg0, c[mt][nt + (kNt / 2)][0] * rsu0),
                   GgmlFastSwiGlu(c[mt][nt][1] * rsg1, c[mt][nt + (kNt / 2)][1] * rsu1));
        store_pair(r0 + 8U, col,
                   GgmlFastSwiGlu(c[mt][nt][2] * rsg0, c[mt][nt + (kNt / 2)][2] * rsu0),
                   GgmlFastSwiGlu(c[mt][nt][3] * rsg1, c[mt][nt + (kNt / 2)][3] * rsu1));
      }
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t col = n0 + (wn * static_cast<std::uint32_t>(kBN / 4)) +
                                (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
      const float rs0 = (col < a.outputs) ? RowScale(w, a.first + col) : 1.0f;
      const float rs1 = (col + 1U < a.outputs) ? RowScale(w, a.first + col + 1U) : 1.0f;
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
  (void)group_shift;
  (void)zero_row;
  (void)l2_group;
#endif
}

template <int kBM, int kBN, int kStages, bool kGlu = false, bool kDistinctX = false>
bool LaunchAffineDensePipeF16ZpInst(const Args& a, std::uint32_t group_shift,
                                    std::uint64_t zero_row, cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = AffineDensePipeF16ZpSharedBytes<kBM, kBN, kStages, kDistinctX>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(AffineDensePipeF16ZpKernel<kBM, kBN, kStages, kGlu, kDistinctX>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
    if (!ok) (void)cudaGetLastError();
  }
  if (!ok) return false;
  const dim3 grid(Blocks(a.outputs, kGlu ? (kBN / 2) : kBN), Blocks(a.rows, kBM));
  const std::uint32_t l2_group = AffineDensePipeL2Group(grid.y, kBM, a.w.k, AffineDeviceOf());
  AffineDensePipeF16ZpKernel<kBM, kBN, kStages, kGlu, kDistinctX>
      <<<grid, kAfDenseThreads, kSmem, s>>>(a, group_shift, zero_row, l2_group);
  return true;
}

inline constexpr std::uint32_t kAfGVecThreads = 256;

__device__ __forceinline__ float AffineDot8(std::uint32_t word, float4 xa, float4 xb) {
  return AffineM1Dot8(word, xa, xb);
}

__device__ __forceinline__ float AffineLoadScalar(const std::uint8_t* base, std::uint64_t row_off,
                                                  std::uint32_t grp, std::uint8_t elem) {
  const std::uint32_t eb = (elem == 3U) ? 4U : 2U;
  return AffineScalar(
      AffineScalarBits(base + row_off + (static_cast<std::uint64_t>(grp) * eb), elem), elem);
}

__device__ __forceinline__ float AffineLoadBf16G32Coal(const std::uint8_t* base,
                                                       std::uint64_t row_off, std::uint32_t grp) {
  const std::uint32_t sp =
      __ldg(reinterpret_cast<const std::uint32_t*>(base + row_off) + (grp >> 1U));
  return __uint_as_float((grp & 1U) != 0U ? (sp & ~0xFFFFU) : (sp << 16U));
}

__device__ __forceinline__ uint4 AffineLoad16(const std::uint8_t* ptr, bool aligned16) {
  if (aligned16) return __ldg(reinterpret_cast<const uint4*>(ptr));
  const uint2 lo = __ldg(reinterpret_cast<const uint2*>(ptr));
  const uint2 hi = __ldg(reinterpret_cast<const uint2*>(ptr + 8U));
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

template <int kBits>
struct AffineCodes32 {
  std::uint32_t w[kBits];
};

template <>
struct AffineCodes32<4> {
  uint4 v;
};

template <int kBits>
__device__ __forceinline__ AffineCodes32<kBits> LoadAffineCodes32(const std::uint8_t* ptr,
                                                                  bool aligned16) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  AffineCodes32<kBits> out;
  if constexpr (kBits == 4) {
    out.v = AffineLoad16(ptr, aligned16);
  } else if constexpr (kBits == 5) {
    const auto* const p4 = reinterpret_cast<const std::uint32_t*>(ptr);
#pragma unroll
    for (int i = 0; i < 5; ++i) out.w[i] = __ldg(p4 + i);
  } else if constexpr (kBits == 6) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 7U) == 0U) {
      const auto* const p8 = reinterpret_cast<const uint2*>(ptr);
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const uint2 v = __ldg(p8 + i);
        out.w[2 * i] = v.x;
        out.w[(2 * i) + 1] = v.y;
      }
    } else {
      const auto* const p4 = reinterpret_cast<const std::uint32_t*>(ptr);
#pragma unroll
      for (int i = 0; i < 6; ++i) out.w[i] = __ldg(p4 + i);
    }
  } else {
    const uint4 lo = AffineLoad16(ptr, aligned16);
    const uint4 hi = AffineLoad16(ptr + 16U, aligned16);
    out.w[0] = lo.x;
    out.w[1] = lo.y;
    out.w[2] = lo.z;
    out.w[3] = lo.w;
    out.w[4] = hi.x;
    out.w[5] = hi.y;
    out.w[6] = hi.z;
    out.w[7] = hi.w;
  }
  return out;
}

// Fast 4/5/6/8-bit bias-mode affine grouped vector kernel for 1..4 decode tokens:
// 32-weight loads per lane with 1-iter register prefetch, up to
// kMaxCols matched pairs per expert sharing a single weight read pass, LOP3
// FP16 nibble/code unpack (0 I2F), coalesced uint scale/bias loads for group=32,
// PDL (coherent non-__ldg loads for offsets/pair_rows/pair_out/x per RE-069),
// and 16-lane half-warps at K == 512 so every lane is utilized.
template <bool kGlu, bool kSub16, int kMaxCols, int kBits = 4>
__global__ void __launch_bounds__(kAfGVecThreads, 2) AffineGroupedVectorKernel(const Args a) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  using Codes = AffineCodes32<kBits>;
  constexpr std::uint64_t kChunkBytes = static_cast<std::uint64_t>(4U * kBits);
  DecodePdlSync();
  const std::uint32_t e = blockIdx.y;
  const Operand w = a.experts[e];
  if (w.k != a.w.k || w.rows != a.w.rows || w.bits != static_cast<std::uint8_t>(kBits)) {
    DecodePdlLc();
    return;
  }
  Operand w2{};
  if constexpr (kGlu) {
    w2 = a.experts2[e];
    if (w2.k != a.w2.k || w2.rows != a.w2.rows || w2.bits != static_cast<std::uint8_t>(kBits)) {
      DecodePdlLc();
      return;
    }
  }
  constexpr std::uint32_t kWidth = kSub16 ? 16U : 32U;
  constexpr std::uint32_t kOuts = kGlu ? 1U : 2U;
  constexpr std::uint32_t kSubsPerBlock = kAfGVecThreads / kWidth;
  const std::uint32_t sub = threadIdx.x / kWidth;
  const std::uint32_t lane = threadIdx.x & (kWidth - 1U);
  const std::uint32_t n0 = ((blockIdx.x * kSubsPerBlock) + sub) * kOuts;
  if (n0 >= a.outputs) {
    DecodePdlLc();
    return;
  }

  const std::uint32_t chunks = w.k >> 5U;  // 32 weights (16 bytes) per chunk
  const std::uint32_t group0 = w.group;
  const std::uint8_t elem_g = w.scale_type & kAffineScaleElement;
  const std::uint32_t row0 = a.first + n0;
  const std::uint64_t srow0 =
      static_cast<std::uint64_t>(row0) * static_cast<std::uint64_t>(w.scale_row_bytes);
  const std::uint8_t* const data0 = w.data + (static_cast<std::uint64_t>(row0) * w.row_bytes);
  const std::uint8_t* const scales0 = w.scales + srow0;
  const std::uint8_t* const biases0 = (w.biases != nullptr) ? (w.biases + srow0) : nullptr;
  const bool al16_0 = ((reinterpret_cast<std::uintptr_t>(data0) & 15U) == 0U);
  const bool coal_s0 =
      (group0 == 32U) && (elem_g == 2U) && ((reinterpret_cast<std::uintptr_t>(scales0) & 3U) == 0U);
  const bool coal_b0 = (biases0 != nullptr) && (group0 == 32U) && (elem_g == 2U) &&
                       ((reinterpret_cast<std::uintptr_t>(biases0) & 3U) == 0U);
  const float rscale0 = RowScale(w, row0);

  // Second weight row: up projection for kGlu, or adjacent output n0 + 1 for !kGlu.
  const bool has1 = kGlu || (n0 + 1U < a.outputs);
  const Operand& w1 = kGlu ? w2 : w;
  const std::uint32_t group1 = w1.group;
  const std::uint32_t row1 = kGlu ? (a.first2 + n0) : (a.first + (has1 ? (n0 + 1U) : n0));
  const std::uint8_t elem1 = w1.scale_type & kAffineScaleElement;
  const std::uint64_t srow1 =
      static_cast<std::uint64_t>(row1) * static_cast<std::uint64_t>(w1.scale_row_bytes);
  const std::uint8_t* const data1 = w1.data + (static_cast<std::uint64_t>(row1) * w1.row_bytes);
  const std::uint8_t* const scales1 = w1.scales + srow1;
  const std::uint8_t* const biases1 = (w1.biases != nullptr) ? (w1.biases + srow1) : nullptr;
  const bool al16_1 = ((reinterpret_cast<std::uintptr_t>(data1) & 15U) == 0U);
  const bool coal_s1 =
      (group1 == 32U) && (elem1 == 2U) && ((reinterpret_cast<std::uintptr_t>(scales1) & 3U) == 0U);
  const bool coal_b1 = (biases1 != nullptr) && (group1 == 32U) && (elem1 == 2U) &&
                       ((reinterpret_cast<std::uintptr_t>(biases1) & 3U) == 0U);
  const float rscale1 = RowScale(w1, row1);

  const auto group_of = [](std::uint32_t c, std::uint32_t g) -> std::uint32_t {
    if (g == 32U) return c;
    if (g == 64U) return c >> 1U;
    if (g == 128U) return c >> 2U;
    return (c << 5U) / g;
  };
  const auto load_weights = [&](std::uint32_t c, Codes& c0, float& s0, float& b0, Codes& c1,
                                float& s1, float& b1) {
    const std::uint32_t grp0 = group_of(c, group0);
    c0 = LoadAffineCodes32<kBits>(data0 + (static_cast<std::uint64_t>(c) * kChunkBytes), al16_0);
    s0 = coal_s0 ? AffineLoadBf16G32Coal(scales0, 0ULL, grp0)
                 : AffineLoadScalar(scales0, 0ULL, grp0, elem_g);
    b0 = (biases0 != nullptr) ? (coal_b0 ? AffineLoadBf16G32Coal(biases0, 0ULL, grp0)
                                         : AffineLoadScalar(biases0, 0ULL, grp0, elem_g))
                              : 0.0f;
    const std::uint32_t grp1 = kGlu ? group_of(c, group1) : grp0;
    c1 = LoadAffineCodes32<kBits>(data1 + (static_cast<std::uint64_t>(c) * kChunkBytes), al16_1);
    s1 = coal_s1 ? AffineLoadBf16G32Coal(scales1, 0ULL, grp1)
                 : AffineLoadScalar(scales1, 0ULL, grp1, elem1);
    b1 = (biases1 != nullptr) ? (coal_b1 ? AffineLoadBf16G32Coal(biases1, 0ULL, grp1)
                                         : AffineLoadScalar(biases1, 0ULL, grp1, elem1))
                              : 0.0f;
  };

  const std::int32_t lo = a.offsets[e];
  const std::int32_t hi = a.offsets[e + 1];
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  if (begin >= end) {
    DecodePdlLc();
    return;
  }

  bool lc_triggered = false;

  for (std::uint32_t m = begin; m < end; m += static_cast<std::uint32_t>(kMaxCols)) {
    const float* xp[kMaxCols];
    std::uint32_t out_row[kMaxCols];
    bool valid[kMaxCols];
    int active_cols = 0;
#pragma unroll
    for (int col = 0; col < kMaxCols; ++col) {
      xp[col] = nullptr;
      out_row[col] = 0U;
      valid[col] = false;
      const std::uint32_t pm = m + static_cast<std::uint32_t>(col);
      if (pm < end) {
        const std::int32_t pr = a.pair_rows[pm];
        if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
          std::uint32_t out = pm;
          bool out_ok = true;
          if (a.pair_out != nullptr) {
            const std::int32_t po = a.pair_out[pm];
            if (po < 0) {
              out_ok = false;
            } else {
              out = static_cast<std::uint32_t>(po);
            }
          }
          if (out_ok) {
            xp[col] = a.x + (static_cast<std::uint64_t>(pr) * a.x_stride);
            out_row[col] = out;
            valid[col] = true;
            ++active_cols;
          }
        }
      }
    }
    if (active_cols == 0) continue;

    float acc0[kMaxCols];
    float acc1[kMaxCols];
#pragma unroll
    for (int col = 0; col < kMaxCols; ++col) {
      acc0[col] = 0.0f;
      acc1[col] = 0.0f;
    }

    if (lane < chunks) {
      Codes c0;
      Codes c1;
      float s0 = 0.0f;
      float b0 = 0.0f;
      float s1 = 0.0f;
      float b1 = 0.0f;
      if constexpr (!kSub16) {
        load_weights(lane, c0, s0, b0, c1, s1, b1);
      }

      for (std::uint32_t c = lane; c < chunks; c += kWidth) {
        Codes nc0;
        Codes nc1;
        float ns0 = 0.0f;
        float nb0 = 0.0f;
        float ns1 = 0.0f;
        float nb1 = 0.0f;
        if constexpr (kSub16) {
          load_weights(c, c0, s0, b0, c1, s1, b1);
        } else {
          const std::uint32_t next_c = c + kWidth;
          if (next_c < chunks) {
            load_weights(next_c, nc0, ns0, nb0, nc1, ns1, nb1);
          }
        }
#pragma unroll
        for (int col = 0; col < kMaxCols; ++col) {
          if (!valid[col]) continue;
          const auto* const x4 = reinterpret_cast<const float4*>(xp[col] + (c << 5U));
          float sx = 0.0f;
          float q0 = 0.0f;
          float q1 = 0.0f;
          if constexpr (kBits == 4) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float4 xa = x4[2 * q];
              const float4 xb = x4[(2 * q) + 1];
              const std::uint32_t w0q = (q == 0)   ? c0.v.x
                                        : (q == 1) ? c0.v.y
                                        : (q == 2) ? c0.v.z
                                                   : c0.v.w;
              const std::uint32_t w1q = (q == 0)   ? c1.v.x
                                        : (q == 1) ? c1.v.y
                                        : (q == 2) ? c1.v.z
                                                   : c1.v.w;
              sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
              q0 += AffineDot8(w0q, xa, xb);
              q1 += AffineDot8(w1q, xa, xb);
            }
          } else {
            sx = AffineSum32(x4);
            q0 = AffineDot32Words<kBits>(c0.w, x4);
            q1 = AffineDot32Words<kBits>(c1.w, x4);
          }
          acc0[col] = fmaf(s0, q0, fmaf(b0, sx, acc0[col]));
          acc1[col] = fmaf(s1, q1, fmaf(b1, sx, acc1[col]));
        }
        if constexpr (!kSub16) {
          c0 = nc0;
          s0 = ns0;
          b0 = nb0;
          c1 = nc1;
          s1 = ns1;
          b1 = nb1;
        }
      }
    }

    if (m + static_cast<std::uint32_t>(kMaxCols) >= end) {
      DecodePdlLc();
      lc_triggered = true;
    }

    const std::uint32_t mask = kSub16 ? (0x0000FFFFU << (threadIdx.x & 16U)) : 0xFFFFFFFFU;
#pragma unroll
    for (int col = 0; col < kMaxCols; ++col) {
      if (!valid[col]) continue;
      if constexpr (!kSub16) {
        acc0[col] += __shfl_down_sync(mask, acc0[col], 16, static_cast<int>(kWidth));
        acc1[col] += __shfl_down_sync(mask, acc1[col], 16, static_cast<int>(kWidth));
      }
      acc0[col] += __shfl_down_sync(mask, acc0[col], 8, static_cast<int>(kWidth));
      acc0[col] += __shfl_down_sync(mask, acc0[col], 4, static_cast<int>(kWidth));
      acc0[col] += __shfl_down_sync(mask, acc0[col], 2, static_cast<int>(kWidth));
      acc0[col] += __shfl_down_sync(mask, acc0[col], 1, static_cast<int>(kWidth));
      acc1[col] += __shfl_down_sync(mask, acc1[col], 8, static_cast<int>(kWidth));
      acc1[col] += __shfl_down_sync(mask, acc1[col], 4, static_cast<int>(kWidth));
      acc1[col] += __shfl_down_sync(mask, acc1[col], 2, static_cast<int>(kWidth));
      acc1[col] += __shfl_down_sync(mask, acc1[col], 1, static_cast<int>(kWidth));
      if (lane == 0U && out_row[col] < a.y_rows) {
        const float v0 = acc0[col] * rscale0;
        const float v1 = acc1[col] * rscale1;
        if constexpr (kGlu) {
          a.y[(static_cast<std::uint64_t>(out_row[col]) * a.y_stride) + n0] =
              GgmlFastSwiGlu(v0, v1);
        } else {
          a.y[(static_cast<std::uint64_t>(out_row[col]) * a.y_stride) + n0] = v0;
          if (has1) {
            a.y[(static_cast<std::uint64_t>(out_row[col]) * a.y_stride) + n0 + 1U] = v1;
          }
        }
      }
    }
  }
  if (!lc_triggered) DecodePdlLc();
}

// Fast dense 4-bit bias-mode affine vector kernel for 1..4 decode rows (e.g.
// small dense projections & MoE shared experts below tensor-core thresholds):
// 128-bit weight loads shared across all kRows rows in registers, exact F32
// arithmetic, bit-exact D-092 row invariance across batch sizes.
template <int kRows, bool kGlu, bool kHalfWarp>
__global__ void __launch_bounds__(kAfGVecThreads) AffineBiasVectorKernel(const Args a) {
  DecodePdlSync();
  constexpr std::uint32_t kWidth = kHalfWarp ? 16U : 32U;
  constexpr std::uint32_t kOuts = kGlu ? 1U : 2U;
  constexpr std::uint32_t kSubsPerBlock = kAfGVecThreads / kWidth;
  const std::uint32_t sub = threadIdx.x / kWidth;
  const std::uint32_t lane = threadIdx.x & (kWidth - 1U);
  const std::uint32_t n0 = ((blockIdx.x * kSubsPerBlock) + sub) * kOuts;
  if (n0 >= a.outputs) {
    DecodePdlLc();
    return;
  }

  const Operand& w = a.w;
  const std::uint32_t chunks = w.k >> 5U;
  const std::uint8_t elem_g = w.scale_type & kAffineScaleElement;
  const std::uint32_t row0 = a.first + n0;
  const std::uint64_t srow0 =
      static_cast<std::uint64_t>(row0) * static_cast<std::uint64_t>(w.scale_row_bytes);
  const std::uint8_t* const data0 = w.data + (static_cast<std::uint64_t>(row0) * w.row_bytes);
  const bool al16_0 = ((reinterpret_cast<std::uintptr_t>(data0) & 15U) == 0U);
  const float rscale0 = RowScale(w, row0);

  const bool has1 = kGlu || (n0 + 1U < a.outputs);
  const Operand& w1 = kGlu ? a.w2 : a.w;
  const std::uint32_t row1 = kGlu ? (a.first2 + n0) : (a.first + (has1 ? (n0 + 1U) : n0));
  const std::uint8_t elem1 = w1.scale_type & kAffineScaleElement;
  const std::uint64_t srow1 =
      static_cast<std::uint64_t>(row1) * static_cast<std::uint64_t>(w1.scale_row_bytes);
  const std::uint8_t* const data1 = w1.data + (static_cast<std::uint64_t>(row1) * w1.row_bytes);
  const bool al16_1 = ((reinterpret_cast<std::uintptr_t>(data1) & 15U) == 0U);
  const float rscale1 = RowScale(w1, row1);

  float acc0[kRows];
  float acc1[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    acc0[r] = 0.0f;
    acc1[r] = 0.0f;
  }

  for (std::uint32_t c = lane; c < chunks; c += kWidth) {
    const std::uint32_t grp0 = (c << 5U) / w.group;
    const uint4 c0 = AffineLoad16(data0 + (c << 4U), al16_0);
    const float s0 = AffineLoadScalar(w.scales, srow0, grp0, elem_g);
    const float b0 = (w.biases != nullptr) ? AffineLoadScalar(w.biases, srow0, grp0, elem_g) : 0.0f;
    const std::uint32_t grp1 = (c << 5U) / w1.group;
    const uint4 c1 = AffineLoad16(data1 + (c << 4U), al16_1);
    const float s1 = AffineLoadScalar(w1.scales, srow1, grp1, elem1);
    const float b1 =
        (w1.biases != nullptr) ? AffineLoadScalar(w1.biases, srow1, grp1, elem1) : 0.0f;
    const std::uint32_t w0_arr[4] = {c0.x, c0.y, c0.z, c0.w};
    const std::uint32_t w1_arr[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const auto* const x4 = reinterpret_cast<const float4*>(
          a.x + (static_cast<std::uint64_t>(r) * a.x_stride) + (c << 5U));
      float sx = 0.0f;
      float q0 = 0.0f;
      float q1 = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
        sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
        q0 += AffineDot8(w0_arr[q], xa, xb);
        q1 += AffineDot8(w1_arr[q], xa, xb);
      }
      acc0[r] = fmaf(s0, q0, fmaf(b0, sx, acc0[r]));
      acc1[r] = fmaf(s1, q1, fmaf(b1, sx, acc1[r]));
    }
  }
  DecodePdlLc();

  const std::uint32_t mask = kHalfWarp ? (0x0000FFFFU << (threadIdx.x & 16U)) : 0xFFFFFFFFU;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    if constexpr (!kHalfWarp) {
      acc0[r] += __shfl_down_sync(mask, acc0[r], 16, static_cast<int>(kWidth));
      acc1[r] += __shfl_down_sync(mask, acc1[r], 16, static_cast<int>(kWidth));
    }
    acc0[r] += __shfl_down_sync(mask, acc0[r], 8, static_cast<int>(kWidth));
    acc0[r] += __shfl_down_sync(mask, acc0[r], 4, static_cast<int>(kWidth));
    acc0[r] += __shfl_down_sync(mask, acc0[r], 2, static_cast<int>(kWidth));
    acc0[r] += __shfl_down_sync(mask, acc0[r], 1, static_cast<int>(kWidth));
    acc1[r] += __shfl_down_sync(mask, acc1[r], 8, static_cast<int>(kWidth));
    acc1[r] += __shfl_down_sync(mask, acc1[r], 4, static_cast<int>(kWidth));
    acc1[r] += __shfl_down_sync(mask, acc1[r], 2, static_cast<int>(kWidth));
    acc1[r] += __shfl_down_sync(mask, acc1[r], 1, static_cast<int>(kWidth));
    if (lane == 0) {
      const float v0 = acc0[r] * rscale0;
      const float v1 = acc1[r] * rscale1;
      if constexpr (kGlu) {
        a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + n0] = GgmlFastSwiGlu(v0, v1);
      } else {
        a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + n0] = v0;
        if (has1) a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + n0 + 1U] = v1;
      }
    }
  }
}

// 8-warp split-K PDL kernel for tiny-N bias-mode affine projections (e.g.
// shared_expert_gate N=1, K=2560): utilizes all 256 threads/CTA with zero
// redundant second-row loads and overlaps via PDL.
template <int kRows>
__global__ void __launch_bounds__(kAfGVecThreads) AffineBiasVectorSmallNKernel(const Args a) {
  DecodePdlSync();
  const std::uint32_t out = blockIdx.x;
  if (out >= a.outputs) {
    DecodePdlLc();
    return;
  }
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const Operand& w = a.w;
  const std::uint32_t chunks = w.k >> 5U;
  const std::uint8_t elem_g = w.scale_type & kAffineScaleElement;
  const std::uint32_t row0 = a.first + out;
  const std::uint64_t srow0 =
      static_cast<std::uint64_t>(row0) * static_cast<std::uint64_t>(w.scale_row_bytes);
  const std::uint8_t* const data0 = w.data + (static_cast<std::uint64_t>(row0) * w.row_bytes);
  const bool al16_0 = ((reinterpret_cast<std::uintptr_t>(data0) & 15U) == 0U);
  const float rscale0 = RowScale(w, row0);

  float acc[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;

  for (std::uint32_t c = tid; c < chunks; c += kAfGVecThreads) {
    const std::uint32_t grp0 = (c << 5U) / w.group;
    const uint4 c0 = AffineLoad16(data0 + (c << 4U), al16_0);
    const float s0 = AffineLoadScalar(w.scales, srow0, grp0, elem_g);
    const float b0 = (w.biases != nullptr) ? AffineLoadScalar(w.biases, srow0, grp0, elem_g) : 0.0f;
    const std::uint32_t w0_arr[4] = {c0.x, c0.y, c0.z, c0.w};
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const auto* const x4 = reinterpret_cast<const float4*>(
          a.x + (static_cast<std::uint64_t>(r) * a.x_stride) + (c << 5U));
      float sx = 0.0f;
      float q0 = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
        sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
        q0 += AffineDot8(w0_arr[q], xa, xb);
      }
      acc[r] = fmaf(s0, q0, fmaf(b0, sx, acc[r]));
    }
  }
  DecodePdlLc();

  __shared__ float red[kAfGVecThreads / 32U][kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    float v = acc[r];
    v += __shfl_down_sync(0xFFFFFFFFU, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFU, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFU, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFU, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFU, v, 1);
    if (lane == 0U) red[warp][r] = v;
  }
  __syncthreads();
  if (tid == 0U) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      float sum = 0.0f;
#pragma unroll
      for (std::uint32_t wp = 0U; wp < (kAfGVecThreads / 32U); ++wp) {
        sum += red[wp][r];
      }
      a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + out] = sum * rscale0;
    }
  }
}

bool AffineGroupedVectorFits(const Operand& w);

template <bool kGlu>
bool TryLaunchAffineBiasVector(const Args& a, Stream stream) {
  if (a.c != nullptr || a.rows < 1U || a.rows > 4U || a.outputs == 0U || a.w.bits != 4U ||
      !AffineGroupedVectorFits(a.w))
    return false;
  if ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U) return false;
  if constexpr (kGlu) {
    if (a.glu != 0U || (a.x2 != nullptr && a.x2 != a.x) || a.w2.bits != 4U ||
        !AffineGroupedVectorFits(a.w2) || a.w2.k != a.w.k)
      return false;
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const auto run = [&]<int kRows>() -> bool {
    if constexpr (!kGlu) {
      if (a.outputs <= 4U && a.w.k >= 1024U) {
        return AffineLaunch<kAfGVecThreads>(AffineBiasVectorSmallNKernel<kRows>, dim3(a.outputs),
                                            0U, s, 1U, a);
      }
    }
    constexpr std::uint32_t kOuts = kGlu ? 1U : 2U;
    if (a.w.k < 1024U) {
      return AffineLaunch<kAfGVecThreads>(AffineBiasVectorKernel<kRows, kGlu, true>,
                                          dim3(Blocks(a.outputs, (kAfGVecThreads / 16U) * kOuts)),
                                          0U, s, 1U, a);
    }
    return AffineLaunch<kAfGVecThreads>(AffineBiasVectorKernel<kRows, kGlu, false>,
                                        dim3(Blocks(a.outputs, (kAfGVecThreads / 32U) * kOuts)), 0U,
                                        s, 1U, a);
  };
  if (a.rows == 1U) return run.template operator()<1>();
  if (a.rows == 2U) return run.template operator()<2>();
  if (a.rows == 3U) return run.template operator()<3>();
  return run.template operator()<4>();
}

bool AffineGroupedVectorFits(const Operand& w) {
  return (w.bits == 4U || w.bits == 5U || w.bits == 6U || w.bits == 8U) &&
         (w.scale_type & kAffineZeroPoint) == 0 && (w.scale_type & kAffineF16Tiles) == 0 &&
         (w.scale_type & kAffineFractionalOffset) == 0 &&
         (w.group == 32U || (w.group >= 64U && (w.group % 64U) == 0U)) &&
         (w.k >= 64U && (w.k % 64U) == 0U) && (w.k % w.group) == 0U;
}

template <int kBM, int kBN, int kStages, bool kBf16In, bool kBf16Scale, bool kBf16Out,
          bool kGlu = false, bool kZeroPoint = false>
bool LaunchAffineDensePipeInst(const Args& a, cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = AffineDensePipeSharedBytes<kBM, kBN, kStages, kBf16Scale>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(AffineDensePipeKernel<kBM, kBN, kStages, kBf16In, kBf16Scale,
                                                    kBf16Out, kGlu, kZeroPoint>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
    if (!ok) (void)cudaGetLastError();
  }
  if (!ok) return false;
  const dim3 grid(Blocks(a.outputs, kGlu ? (kBN / 2) : kBN), Blocks(a.rows, kBM));
  const std::uint32_t l2_group = AffineDensePipeL2Group(grid.y, kBM, a.w.k, AffineDeviceOf());
  AffineDensePipeKernel<kBM, kBN, kStages, kBf16In, kBf16Scale, kBf16Out, kGlu, kZeroPoint>
      <<<grid, kAfDenseThreads, kSmem, s>>>(a, l2_group);
  return true;
}

template <bool kIn, bool kScale, bool kOut, bool kGlu = false, bool kZeroPoint = false>
Status LaunchAffineDensePipeKind(const Args& a, bool wide_m, cudaStream_t s) {
  const char* const name =
      kGlu ? "llmp.decode.affine_dense_pipe_glu" : "llmp.decode.affine_dense_pipe";
  if (wide_m &&
      LaunchAffineDensePipeInst<kAfDenseBMWide, kAfDenseBN, 2, kIn, kScale, kOut, kGlu, kZeroPoint>(
          a, s)) {
    return Launched(name);
  }
  if (LaunchAffineDensePipeInst<kAfDenseBM, kAfDenseBN, 2, kIn, kScale, kOut, kGlu, kZeroPoint>(
          a, s)) {
    return Launched(name);
  }
  return std::unexpected("dense pipe: device lacks required shared memory");
}

template <int kBM, int kBN, int kStages, bool kBf16Out>
bool LaunchAffineDensePipeHcMixInst(const Args& a, cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = AffineDensePipeSharedBytes<kBM, kBN, kStages, true>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(AffineDensePipeHcMixKernel<kBM, kBN, kStages, kBf16Out>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
    if (!ok) (void)cudaGetLastError();
  }
  if (!ok) return false;
  const dim3 grid(Blocks(a.outputs, 32U), Blocks(a.rows, kBM));
  const std::uint32_t l2_group = AffineDensePipeL2Group(grid.y, kBM, a.w.k, AffineDeviceOf());
  AffineDensePipeHcMixKernel<kBM, kBN, kStages, kBf16Out>
      <<<grid, kAfDenseThreads, kSmem, s>>>(a, l2_group);
  return true;
}

template <int kBM, int kStages, bool kGlu, bool kBf16In, bool kBf16Scale, bool kBf16Out,
          bool kCombine = false, int kBits = 4>
bool LaunchAffineGroupedPipeKernelInst(const Args& a, dim3 grid, cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = AffineGroupedPipeSharedBytes<kBM, kStages, kBf16Scale, kBits>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(AffineGroupedPipeKernel<kBM, kStages, kGlu, kBf16In, kBf16Scale,
                                                      kBf16Out, kCombine, kBits>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
  }
  if (!ok) {
    (void)cudaGetLastError();
    return false;
  }
  AffineGroupedPipeKernel<kBM, kStages, kGlu, kBf16In, kBf16Scale, kBf16Out, kCombine, kBits>
      <<<grid, kAfPipeThreads, kSmem, s>>>(a);
  return true;
}

template <bool kGlu, bool kBf16In, bool kBf16Out, bool kCombine, int kBits>
bool LaunchAffineGroupedPipeBits(const Args& a, cudaStream_t s) {
  constexpr std::uint32_t kOutTile = kGlu ? (kAfPipeBN / 2) : kAfPipeBN;
  const std::uint32_t tile_m =
      (a.tile_descs != nullptr && a.tile_count != nullptr &&
       (a.tile_m == kAffineGroupedPipeBM || a.tile_m == kAffineGroupedPipeBMWide))
          ? a.tile_m
          : AffineGroupedPipeTileM(a.pairs, a.experts_count);
  const bool wide_m = (tile_m == kAffineGroupedPipeBMWide);
  const bool use_tiles = (a.tile_descs != nullptr && a.tile_count != nullptr && a.tile_m == tile_m);
  const std::uint32_t n_blocks = Blocks(a.outputs, kOutTile);
  const bool bf16_scale = (a.w.scale_type & kAffineScaleElement) == 2U &&
                          (!kGlu || (a.w2.scale_type & kAffineScaleElement) == 2U);
  auto make_tile_grid = [&](std::uint32_t max_tiles) -> dim3 {
    if constexpr (kCombine) {
      // Keep the active F32 atomic output slice within ~5/6 of device L2 cache
      // (20 MiB on 24 MiB GB10 -> 4 groups of 5 N-tiles at T=8192, W=2560;
      // 5 MiB on 6 MiB RTX 3080 Ti).
      const std::uint64_t l2_slice_bytes = AffineL2AtomicSliceBytes(AffineDeviceOf());
      const std::uint64_t tile_bytes =
          static_cast<std::uint64_t>(kAfPipeBN) * a.y_rows * sizeof(float);
      const std::uint32_t n_group =
          tile_bytes > 0U
              ? static_cast<std::uint32_t>(std::clamp<std::uint64_t>(
                    l2_slice_bytes / tile_bytes, 1ULL, static_cast<std::uint64_t>(n_blocks)))
              : n_blocks;
      const std::uint32_t gz = (n_blocks + n_group - 1U) / n_group;
      return dim3(n_group, max_tiles, gz);
    }
    return dim3(n_blocks, max_tiles, 1U);
  };
  if (wide_m) {
    const dim3 grid =
        use_tiles
            ? make_tile_grid(static_cast<std::uint32_t>(std::min<std::uint64_t>(
                  MaxGroupedTiles(a.pairs, a.experts_count, kAffineGroupedPipeBMWide), 65535U)))
            : dim3(n_blocks, GroupedPipeSplitM(a.pairs, a.experts_count, kAfPipeBMWide),
                   a.experts_count);
    if (grid.y == 0) return true;
    if (bf16_scale) {
      return LaunchAffineGroupedPipeKernelInst<kAfPipeBMWide, 2, kGlu, kBf16In, true, kBf16Out,
                                               kCombine, kBits>(a, grid, s);
    }
    return LaunchAffineGroupedPipeKernelInst<kAfPipeBMWide, 2, kGlu, kBf16In, false, kBf16Out,
                                             kCombine, kBits>(a, grid, s);
  }
  const dim3 grid =
      use_tiles ? make_tile_grid(static_cast<std::uint32_t>(std::min<std::uint64_t>(
                      MaxGroupedTiles(a.pairs, a.experts_count, kAffineGroupedPipeBM), 65535U)))
                : dim3(n_blocks, GroupedPipeSplit(a.pairs, a.experts_count), a.experts_count);
  if (grid.y == 0) return true;
  if constexpr (kBits == 8) {
    // 8-bit BM=64 kStages=2 uses 34,816 B (36,864 B F32 scales) -> 2 CTAs/SM on 101 KiB SMEM
    // (kStages=3 would exceed 50 KiB and drop occupancy to 1 CTA/SM).
    if (bf16_scale) {
      return LaunchAffineGroupedPipeKernelInst<kAfPipeBM, 2, kGlu, kBf16In, true, kBf16Out,
                                               kCombine, kBits>(a, grid, s);
    }
    return LaunchAffineGroupedPipeKernelInst<kAfPipeBM, 2, kGlu, kBf16In, false, kBf16Out, kCombine,
                                             kBits>(a, grid, s);
  } else {
    if (bf16_scale) {
      if (LaunchAffineGroupedPipeKernelInst<kAfPipeBM, 3, kGlu, kBf16In, true, kBf16Out, kCombine,
                                            kBits>(a, grid, s)) {
        return true;
      }
      return LaunchAffineGroupedPipeKernelInst<kAfPipeBM, 2, kGlu, kBf16In, true, kBf16Out,
                                               kCombine, kBits>(a, grid, s);
    }
    if (LaunchAffineGroupedPipeKernelInst<kAfPipeBM, 3, kGlu, kBf16In, false, kBf16Out, kCombine,
                                          kBits>(a, grid, s)) {
      return true;
    }
    return LaunchAffineGroupedPipeKernelInst<kAfPipeBM, 2, kGlu, kBf16In, false, kBf16Out, kCombine,
                                             kBits>(a, grid, s);
  }
}

template <bool kGlu, bool kBf16In, bool kBf16Out, bool kCombine = false>
bool LaunchAffineGroupedPipeInst(const Args& a, cudaStream_t s) {
  switch (a.w.bits) {
    case 4U:
      return LaunchAffineGroupedPipeBits<kGlu, kBf16In, kBf16Out, kCombine, 4>(a, s);
    case 5U:
      return LaunchAffineGroupedPipeBits<kGlu, kBf16In, kBf16Out, kCombine, 5>(a, s);
    case 6U:
      return LaunchAffineGroupedPipeBits<kGlu, kBf16In, kBf16Out, kCombine, 6>(a, s);
    case 8U:
      return LaunchAffineGroupedPipeBits<kGlu, kBf16In, kBf16Out, kCombine, 8>(a, s);
    default:
      return false;
  }
}

__device__ __forceinline__ AffineVec256 AffineLoad32(const std::uint8_t* ptr, bool aligned32) {
  if (aligned32) return LoadAffine256NoAlloc(ptr);
  // MakeOperand guarantees 8-byte alignment for weight data.
  const auto* const p8 = reinterpret_cast<const uint2*>(ptr);
  const uint2 v0 = __ldg(p8);
  const uint2 v1 = __ldg(p8 + 1);
  const uint2 v2 = __ldg(p8 + 2);
  const uint2 v3 = __ldg(p8 + 3);
  return AffineVec256{make_uint4(v0.x, v0.y, v1.x, v1.y), make_uint4(v2.x, v2.y, v3.x, v3.y)};
}

__device__ __forceinline__ std::uint32_t AffineLoadU32Pair(const std::uint8_t* base,
                                                           std::uint32_t idx, bool aligned4) {
  if (aligned4) return __ldg(reinterpret_cast<const std::uint32_t*>(base) + idx);
  const auto* const p16 = reinterpret_cast<const std::uint16_t*>(base) + (idx * 2U);
  return static_cast<std::uint32_t>(__ldg(p16)) |
         (static_cast<std::uint32_t>(__ldg(p16 + 1U)) << 16U);
}

__device__ __forceinline__ void AffinePrefetchL2(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("prefetch.global.L2 [%0];" : : "l"(ptr));
#else
  (void)ptr;
#endif
}

template <int kBits>
__device__ __forceinline__ AffineCodes64<kBits> LoadAffineCodes64Slow(const std::uint8_t* ptr) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  AffineCodes64<kBits> out;
  if constexpr (kBits == 4) {
    out.v = AffineLoad32(ptr, false);
  } else {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 7U) == 0U) {
      const auto* const p8 = reinterpret_cast<const uint2*>(ptr);
#pragma unroll
      for (int i = 0; i < kBits; ++i) {
        const uint2 v = __ldg(p8 + i);
        out.w[2 * i] = v.x;
        out.w[(2 * i) + 1] = v.y;
      }
    } else {
      const auto* const p4 = reinterpret_cast<const std::uint32_t*>(ptr);
#pragma unroll
      for (int i = 0; i < 2 * kBits; ++i) {
        out.w[i] = __ldg(p4 + i);
      }
    }
  }
  return out;
}

// M3.7 W5/W12A/W24A + M3.8 W2-10: 64-weight/lane L1::no_allocate.L2::256B
// grouped vector kernel for 4/5/6/8-bit bias-mode BF16 affine MoE (group=32
// and group=64) at 1..4 decode tokens. 128 threads/CTA x 4 CTAs/SM (16
// warps/SM, <=128 regs, STACK:0), 4 weight rows per warp/half-warp on the
// dominant single-slot path (kGlu: 2 outputs = 2 gate + 2 up; plain: 4
// outputs) with next-step L2 prefetch on codes/scales/biases, and a fast
// aligned 2-row x 2-slot unpack-once path on multi-slot experts.
inline constexpr std::uint32_t kAfGVec256Threads = 128U;

template <bool kGlu, bool kGrp32, std::uint32_t kWidth, int kMaxCols, int kBits = 4>
__global__ void __launch_bounds__(kAfGVec256Threads, 4) AffineGroupedVector256Kernel(const Args a) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  static_assert(kWidth == 8U || kWidth == 16U || kWidth == 32U);
  using Codes = AffineCodes64<kBits>;
  constexpr std::uint64_t kStepBytes = static_cast<std::uint64_t>(8U * kBits);
  constexpr std::uintptr_t kAlignMask = (kBits == 4) ? 31U : (kBits == 5) ? 7U : 15U;
  DecodePdlSync();
  const std::uint32_t e = blockIdx.y;
  constexpr std::uint32_t kOuts = kGlu ? 2U : 4U;
  constexpr std::uint32_t kSubsPerBlock = kAfGVec256Threads / kWidth;
  const std::uint32_t sub = threadIdx.x / kWidth;
  const std::uint32_t lane = threadIdx.x & (kWidth - 1U);
  const std::uint32_t n0 = ((blockIdx.x * kSubsPerBlock) + sub) * kOuts;
  if (n0 >= a.outputs) {
    DecodePdlLc();
    return;
  }

  // Coherent non-__ldg loads for producer-written offsets/pair_rows/pair_out/x per RE-069.
  const std::int32_t lo = a.offsets[e];
  const std::int32_t hi = a.offsets[e + 1];
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  if (begin >= end) {
    DecodePdlLc();
    return;
  }

  const std::uint32_t groups64 = a.w.k >> 6U;  // 64 weights (8 * kBits bytes) per lane step
  bool all_aligned = false;
  {
    const Operand w = a.experts[e];
    if (w.k != a.w.k || w.rows != a.w.rows || w.bits != static_cast<std::uint8_t>(kBits)) {
      DecodePdlLc();
      return;
    }
    all_aligned =
        (((reinterpret_cast<std::uintptr_t>(w.data) | w.row_bytes) & kAlignMask) == 0U) &&
        (!kGrp32 ||
         ((((reinterpret_cast<std::uintptr_t>(w.scales) | w.scale_row_bytes) & 3U) == 0U) &&
          (w.biases == nullptr ||
           (((reinterpret_cast<std::uintptr_t>(w.biases) | w.scale_row_bytes) & 3U) == 0U))));
    if constexpr (kGlu) {
      const Operand w2 = a.experts2[e];
      if (w2.k != a.w2.k || w2.rows != a.w2.rows || w2.bits != static_cast<std::uint8_t>(kBits)) {
        DecodePdlLc();
        return;
      }
      all_aligned =
          all_aligned &&
          (((reinterpret_cast<std::uintptr_t>(w2.data) | w2.row_bytes) & kAlignMask) == 0U) &&
          (!kGrp32 ||
           ((((reinterpret_cast<std::uintptr_t>(w2.scales) | w2.scale_row_bytes) & 3U) == 0U) &&
            (w2.biases == nullptr ||
             (((reinterpret_cast<std::uintptr_t>(w2.biases) | w2.scale_row_bytes) & 3U) == 0U))));
    }
  }
  const std::uint32_t mask = (kWidth == 8U)    ? (0x000000FFU << (threadIdx.x & 24U))
                             : (kWidth == 16U) ? (0x0000FFFFU << (threadIdx.x & 16U))
                                               : 0xFFFFFFFFU;

  // 4 logical weight rows per warp/half-warp with a single CTA-uniform
  // per-expert alignment predicate (1 branch per expert, zero inner diamonds):
  //   kGlu:  [gate(n0), up(n0), gate(n0+1), up(n0+1)]
  //   plain: [row(n0), row(n0+1), row(n0+2), row(n0+3)]
  // Read Operand fields from L1-cached a.experts[e] / a.experts2[e] inside the
  // load/prefetch helpers so 10+ pointer/stride regs are not kept live across
  // q=0..7 (keeps REG <= 128, STACK:0, 4 CTAs/SM).
  const auto load_codes_fast = [&](const Operand* ops, std::uint32_t row,
                                   std::uint32_t g) -> Codes {
    const std::uint8_t* const data = ops[e].data;
    const std::uint32_t row_bytes = ops[e].row_bytes;
    return LoadAffineCodes64NoAlloc<kBits>(data + (static_cast<std::uint64_t>(row) * row_bytes) +
                                           (static_cast<std::uint64_t>(g) * kStepBytes));
  };
  const auto load_sb_fast = [&](const Operand* ops, std::uint32_t row, std::uint32_t g,
                                std::uint32_t& sba, std::uint32_t& sbb) {
    const std::uint8_t* const scales = ops[e].scales;
    const std::uint8_t* const biases = ops[e].biases;
    const std::uint32_t scale_row_bytes = ops[e].scale_row_bytes;
    const std::uint64_t srow =
        static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(scale_row_bytes);
    const std::uint8_t* const sp = scales + srow;
    const std::uint8_t* const bp = (biases != nullptr) ? (biases + srow) : nullptr;
    if constexpr (kGrp32) {
      sba = __ldg(reinterpret_cast<const std::uint32_t*>(sp) + g);
      sbb = (bp != nullptr) ? __ldg(reinterpret_cast<const std::uint32_t*>(bp) + g) : 0U;
    } else {
      const std::uint32_t sv = __ldg(reinterpret_cast<const std::uint16_t*>(sp) + g);
      const std::uint32_t bv =
          (bp != nullptr) ? __ldg(reinterpret_cast<const std::uint16_t*>(bp) + g) : 0U;
      sba = sv | (bv << 16U);
      sbb = 0U;
    }
  };
  const auto prefetch_fast = [&](const Operand* ops, std::uint32_t row, std::uint32_t ng) {
    const std::uint8_t* const data = ops[e].data;
    const std::uint32_t row_bytes = ops[e].row_bytes;
    AffinePrefetchL2(data + (static_cast<std::uint64_t>(row) * row_bytes) +
                     (static_cast<std::uint64_t>(ng) * kStepBytes));
    const std::uint8_t* const scales = ops[e].scales;
    const std::uint8_t* const biases = ops[e].biases;
    const std::uint32_t scale_row_bytes = ops[e].scale_row_bytes;
    const std::uint64_t srow =
        static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(scale_row_bytes);
    const std::uint64_t soff = static_cast<std::uint64_t>(ng) << (kGrp32 ? 2U : 1U);
    AffinePrefetchL2(scales + srow + soff);
    if (biases != nullptr) {
      AffinePrefetchL2(biases + srow + soff);
    }
  };
  const auto load_row_slow = [&](const Operand* ops, std::uint32_t row, std::uint32_t g, Codes& c,
                                 std::uint32_t& sba, std::uint32_t& sbb) {
    const std::uint8_t* const data = ops[e].data;
    const std::uint32_t row_bytes = ops[e].row_bytes;
    const std::uint8_t* const scales = ops[e].scales;
    const std::uint8_t* const biases = ops[e].biases;
    const std::uint32_t scale_row_bytes = ops[e].scale_row_bytes;
    const std::uint8_t* const dptr = data + (static_cast<std::uint64_t>(row) * row_bytes) +
                                     (static_cast<std::uint64_t>(g) * kStepBytes);
    c = LoadAffineCodes64Slow<kBits>(dptr);
    const std::uint64_t srow =
        static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(scale_row_bytes);
    const std::uint8_t* const sp = scales + srow;
    const std::uint8_t* const bp = (biases != nullptr) ? (biases + srow) : nullptr;
    if constexpr (kGrp32) {
      sba = AffineLoadU32Pair(sp, g, false);
      sbb = (bp != nullptr) ? AffineLoadU32Pair(bp, g, false) : 0U;
    } else {
      const std::uint32_t sv = __ldg(reinterpret_cast<const std::uint16_t*>(sp) + g);
      const std::uint32_t bv =
          (bp != nullptr) ? __ldg(reinterpret_cast<const std::uint16_t*>(bp) + g) : 0U;
      sba = sv | (bv << 16U);
      sbb = 0U;
    }
  };

  const auto reduce_sub = [&](float v) -> float {
    if constexpr (kWidth == 32U) {
      v += __shfl_down_sync(mask, v, 16, 32);
    }
    if constexpr (kWidth >= 16U) {
      v += __shfl_down_sync(mask, v, 8, static_cast<int>(kWidth));
    }
    v += __shfl_down_sync(mask, v, 4, static_cast<int>(kWidth));
    v += __shfl_down_sync(mask, v, 2, static_cast<int>(kWidth));
    v += __shfl_down_sync(mask, v, 1, static_cast<int>(kWidth));
    return v;
  };

  if (end - begin == 1U && all_aligned) {
    const std::int32_t pr = a.pair_rows[begin];
    if (pr < 0 || static_cast<std::uint32_t>(pr) >= a.x_rows) {
      DecodePdlLc();
      return;
    }
    if (a.pair_out != nullptr && a.pair_out[begin] < 0) {
      DecodePdlLc();
      return;
    }
    const float* const xp = a.x + (static_cast<std::uint64_t>(pr) * a.x_stride);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (lane < groups64) {
      if constexpr (kBits == 4) {
        for (std::uint32_t g = lane; g < groups64; g += kWidth) {
          const std::uint32_t o0 = n0;
          const std::uint32_t o1 = (n0 + 1U < a.outputs) ? (n0 + 1U) : n0;
          Codes c[4];
          std::uint32_t sba[4], sbb[4];
          if constexpr (kGlu) {
            c[0] = load_codes_fast(a.experts, a.first + o0, g);
            load_sb_fast(a.experts, a.first + o0, g, sba[0], sbb[0]);
            c[1] = load_codes_fast(a.experts2, a.first2 + o0, g);
            load_sb_fast(a.experts2, a.first2 + o0, g, sba[1], sbb[1]);
            c[2] = load_codes_fast(a.experts, a.first + o1, g);
            load_sb_fast(a.experts, a.first + o1, g, sba[2], sbb[2]);
            c[3] = load_codes_fast(a.experts2, a.first2 + o1, g);
            load_sb_fast(a.experts2, a.first2 + o1, g, sba[3], sbb[3]);
            const std::uint32_t ng = g + kWidth;
            if (ng < groups64) {
              prefetch_fast(a.experts, a.first + o0, ng);
              prefetch_fast(a.experts2, a.first2 + o0, ng);
              prefetch_fast(a.experts, a.first + o1, ng);
              prefetch_fast(a.experts2, a.first2 + o1, ng);
            }
          } else {
            const std::uint32_t o2 = (n0 + 2U < a.outputs) ? (n0 + 2U) : n0;
            const std::uint32_t o3 = (n0 + 3U < a.outputs) ? (n0 + 3U) : n0;
            c[0] = load_codes_fast(a.experts, a.first + o0, g);
            load_sb_fast(a.experts, a.first + o0, g, sba[0], sbb[0]);
            c[1] = load_codes_fast(a.experts, a.first + o1, g);
            load_sb_fast(a.experts, a.first + o1, g, sba[1], sbb[1]);
            c[2] = load_codes_fast(a.experts, a.first + o2, g);
            load_sb_fast(a.experts, a.first + o2, g, sba[2], sbb[2]);
            c[3] = load_codes_fast(a.experts, a.first + o3, g);
            load_sb_fast(a.experts, a.first + o3, g, sba[3], sbb[3]);
            const std::uint32_t ng = g + kWidth;
            if (ng < groups64) {
              prefetch_fast(a.experts, a.first + o0, ng);
              prefetch_fast(a.experts, a.first + o1, ng);
              prefetch_fast(a.experts, a.first + o2, ng);
              prefetch_fast(a.experts, a.first + o3, ng);
            }
          }
          const auto* const x4 = reinterpret_cast<const float4*>(xp + (g << 6U));
          if constexpr (kGrp32) {
            float sx0 = 0.0f;
            float qd0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float4 xa = x4[2 * q];
              const float4 xb = x4[(2 * q) + 1];
              sx0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const std::uint32_t wq = (q == 0)   ? c[r].v.lo.x
                                         : (q == 1) ? c[r].v.lo.y
                                         : (q == 2) ? c[r].v.lo.z
                                                    : c[r].v.lo.w;
                qd0[r] += AffineDot8(wq, xa, xb);
              }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              acc[r] = fmaf(__uint_as_float(sba[r] << 16U), qd0[r],
                            fmaf(__uint_as_float(sbb[r] << 16U), sx0, acc[r]));
            }
            float sx1 = 0.0f;
            float qd1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float4 xa = x4[8 + (2 * q)];
              const float4 xb = x4[8 + (2 * q) + 1];
              sx1 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const std::uint32_t wq = (q == 0)   ? c[r].v.hi.x
                                         : (q == 1) ? c[r].v.hi.y
                                         : (q == 2) ? c[r].v.hi.z
                                                    : c[r].v.hi.w;
                qd1[r] += AffineDot8(wq, xa, xb);
              }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              acc[r] = fmaf(__uint_as_float(sba[r] & ~0xFFFFU), qd1[r],
                            fmaf(__uint_as_float(sbb[r] & ~0xFFFFU), sx1, acc[r]));
            }
          } else {
            float sx = 0.0f;
            float qd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int q = 0; q < 8; ++q) {
              const float4 xa = x4[2 * q];
              const float4 xb = x4[(2 * q) + 1];
              sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const std::uint32_t wq = (q == 0)   ? c[r].v.lo.x
                                         : (q == 1) ? c[r].v.lo.y
                                         : (q == 2) ? c[r].v.lo.z
                                         : (q == 3) ? c[r].v.lo.w
                                         : (q == 4) ? c[r].v.hi.x
                                         : (q == 5) ? c[r].v.hi.y
                                         : (q == 6) ? c[r].v.hi.z
                                                    : c[r].v.hi.w;
                qd[r] += AffineDot8(wq, xa, xb);
              }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              acc[r] = fmaf(__uint_as_float(sba[r] << 16U), qd[r],
                            fmaf(__uint_as_float(sba[r] & ~0xFFFFU), sx, acc[r]));
            }
          }
        }
      } else {
        // 5/6/8-bit: process 2 rows at a time to keep REG <= 128, STACK:0, 4 CTAs/SM.
        const Operand* const ops1 = kGlu ? a.experts2 : a.experts;
        for (std::uint32_t g = lane; g < groups64; g += kWidth) {
          const auto* const x4 = reinterpret_cast<const float4*>(xp + (g << 6U));
          const float sx0 = AffineSum32(x4);
          const float sx1 = AffineSum32(x4 + 8);
          const std::uint32_t ng = g + kWidth;
#pragma unroll
          for (std::uint32_t pair = 0U; pair < 2U; ++pair) {
            const std::uint32_t pn = n0 + (kGlu ? pair : (pair * 2U));
            const std::uint32_t o0 = (pn < a.outputs) ? pn : n0;
            const std::uint32_t o1 = kGlu ? o0 : ((pn + 1U < a.outputs) ? (pn + 1U) : n0);
            const std::uint32_t r0 = a.first + o0;
            const std::uint32_t r1 = kGlu ? (a.first2 + o0) : (a.first + o1);
            const Codes c0 = load_codes_fast(a.experts, r0, g);
            std::uint32_t sba0 = 0U, sbb0 = 0U;
            load_sb_fast(a.experts, r0, g, sba0, sbb0);
            const Codes c1 = load_codes_fast(ops1, r1, g);
            std::uint32_t sba1 = 0U, sbb1 = 0U;
            load_sb_fast(ops1, r1, g, sba1, sbb1);
            if (pair == 0U) {
              const std::uint32_t pn1 = n0 + (kGlu ? 1U : 2U);
              const std::uint32_t o2 = (pn1 < a.outputs) ? pn1 : n0;
              const std::uint32_t o3 = kGlu ? o2 : ((pn1 + 1U < a.outputs) ? (pn1 + 1U) : n0);
              prefetch_fast(a.experts, a.first + o2, g);
              prefetch_fast(ops1, kGlu ? (a.first2 + o2) : (a.first + o3), g);
            }
            if (ng < groups64) {
              prefetch_fast(a.experts, r0, ng);
              prefetch_fast(ops1, r1, ng);
            }
            const float q0a = AffineDot32Half<kBits>(c0, 0, x4);
            const float q1a = AffineDot32Half<kBits>(c1, 0, x4);
            const float q0b = AffineDot32Half<kBits>(c0, 1, x4 + 8);
            const float q1b = AffineDot32Half<kBits>(c1, 1, x4 + 8);
            if constexpr (kGrp32) {
              acc[pair * 2U] = fmaf(__uint_as_float(sba0 << 16U), q0a,
                                    fmaf(__uint_as_float(sbb0 << 16U), sx0, acc[pair * 2U]));
              acc[(pair * 2U) + 1U] =
                  fmaf(__uint_as_float(sba1 << 16U), q1a,
                       fmaf(__uint_as_float(sbb1 << 16U), sx0, acc[(pair * 2U) + 1U]));
              acc[pair * 2U] = fmaf(__uint_as_float(sba0 & ~0xFFFFU), q0b,
                                    fmaf(__uint_as_float(sbb0 & ~0xFFFFU), sx1, acc[pair * 2U]));
              acc[(pair * 2U) + 1U] =
                  fmaf(__uint_as_float(sba1 & ~0xFFFFU), q1b,
                       fmaf(__uint_as_float(sbb1 & ~0xFFFFU), sx1, acc[(pair * 2U) + 1U]));
            } else {
              acc[pair * 2U] =
                  fmaf(__uint_as_float(sba0 << 16U), q0a + q0b,
                       fmaf(__uint_as_float(sba0 & ~0xFFFFU), sx0 + sx1, acc[pair * 2U]));
              acc[(pair * 2U) + 1U] =
                  fmaf(__uint_as_float(sba1 << 16U), q1a + q1b,
                       fmaf(__uint_as_float(sba1 & ~0xFFFFU), sx0 + sx1, acc[(pair * 2U) + 1U]));
            }
          }
        }
      }
    }
    const std::uint32_t out_row = (lane == 0U && a.pair_out != nullptr)
                                      ? static_cast<std::uint32_t>(a.pair_out[begin])
                                      : begin;
    DecodePdlLc();
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = reduce_sub(acc[r]);
    if (lane == 0U && out_row < a.y_rows) {
      const std::uint64_t y_base_off = static_cast<std::uint64_t>(out_row) * a.y_stride;
      if constexpr (kGlu) {
        a.y[y_base_off + n0] = GgmlFastSwiGlu(acc[0] * RowScale(a.experts[e], a.first + n0),
                                              acc[1] * RowScale(a.experts2[e], a.first2 + n0));
        if (n0 + 1U < a.outputs) {
          a.y[y_base_off + n0 + 1U] =
              GgmlFastSwiGlu(acc[2] * RowScale(a.experts[e], a.first + n0 + 1U),
                             acc[3] * RowScale(a.experts2[e], a.first2 + n0 + 1U));
        }
      } else {
        a.y[y_base_off + n0] = acc[0] * RowScale(a.experts[e], a.first + n0);
        if (n0 + 1U < a.outputs)
          a.y[y_base_off + n0 + 1U] = acc[1] * RowScale(a.experts[e], a.first + n0 + 1U);
        if (n0 + 2U < a.outputs)
          a.y[y_base_off + n0 + 2U] = acc[2] * RowScale(a.experts[e], a.first + n0 + 2U);
        if (n0 + 3U < a.outputs)
          a.y[y_base_off + n0 + 3U] = acc[3] * RowScale(a.experts[e], a.first + n0 + 3U);
      }
    }
    return;
  }

  if (all_aligned) {
    // Fast aligned multi-slot path: 2 rows x 2 slots at a time using
    // LoadAffine256NoAlloc + next-step L2 prefetch while preserving STACK:0
    // and 4 CTAs/SM.
    const Operand* const ops1 = kGlu ? a.experts2 : a.experts;
    for (std::uint32_t m = begin; m < end; m += 2U) {
      const std::int32_t pr0_raw = a.pair_rows[m];
      const bool valid0 = pr0_raw >= 0 && static_cast<std::uint32_t>(pr0_raw) < a.x_rows &&
                          (a.pair_out == nullptr || a.pair_out[m] >= 0);
      bool valid1 = false;
      std::int32_t pr1_raw = -1;
      if (m + 1U < end) {
        pr1_raw = a.pair_rows[m + 1U];
        valid1 = pr1_raw >= 0 && static_cast<std::uint32_t>(pr1_raw) < a.x_rows &&
                 (a.pair_out == nullptr || a.pair_out[m + 1U] >= 0);
      }
      if (!valid0 && !valid1) continue;
      const float* const xp0 =
          valid0 ? (a.x + (static_cast<std::uint64_t>(pr0_raw) * a.x_stride)) : a.x;
      const float* const xp1 =
          valid1 ? (a.x + (static_cast<std::uint64_t>(pr1_raw) * a.x_stride)) : xp0;

      for (std::uint32_t pair = 0U; pair < 2U; ++pair) {
        const std::uint32_t pn = n0 + (kGlu ? pair : (pair * 2U));
        if (pn >= a.outputs) break;
        const bool has1 = kGlu || (pn + 1U < a.outputs);
        const std::uint32_t row0 = a.first + pn;
        const std::uint32_t row1 = kGlu ? (a.first2 + pn) : (a.first + (has1 ? (pn + 1U) : pn));

        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        if (lane < groups64) {
          for (std::uint32_t g = lane; g < groups64; g += kWidth) {
            const Codes c0 = load_codes_fast(a.experts, row0, g);
            std::uint32_t sba0 = 0U, sbb0 = 0U;
            load_sb_fast(a.experts, row0, g, sba0, sbb0);
            const Codes c1 = load_codes_fast(ops1, row1, g);
            std::uint32_t sba1 = 0U, sbb1 = 0U;
            load_sb_fast(ops1, row1, g, sba1, sbb1);
            const std::uint32_t ng = g + kWidth;
            if (ng < groups64) {
              prefetch_fast(a.experts, row0, ng);
              prefetch_fast(ops1, row1, ng);
            }
            const auto* const x4_0 = reinterpret_cast<const float4*>(xp0 + (g << 6U));
            const auto* const x4_1 = reinterpret_cast<const float4*>(xp1 + (g << 6U));
            if constexpr (kBits == 4) {
              if constexpr (kGrp32) {
                if (valid0) {
                  float sx0 = 0.0f, q00 = 0.0f, q10 = 0.0f;
#pragma unroll
                  for (int q = 0; q < 4; ++q) {
                    const float4 xa = x4_0[2 * q];
                    const float4 xb = x4_0[(2 * q) + 1];
                    sx0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    const std::uint32_t wq0 = (q == 0)   ? c0.v.lo.x
                                              : (q == 1) ? c0.v.lo.y
                                              : (q == 2) ? c0.v.lo.z
                                                         : c0.v.lo.w;
                    const std::uint32_t wq1 = (q == 0)   ? c1.v.lo.x
                                              : (q == 1) ? c1.v.lo.y
                                              : (q == 2) ? c1.v.lo.z
                                                         : c1.v.lo.w;
                    q00 += AffineDot8(wq0, xa, xb);
                    q10 += AffineDot8(wq1, xa, xb);
                  }
                  a00 = fmaf(__uint_as_float(sba0 << 16U), q00,
                             fmaf(__uint_as_float(sbb0 << 16U), sx0, a00));
                  a10 = fmaf(__uint_as_float(sba1 << 16U), q10,
                             fmaf(__uint_as_float(sbb1 << 16U), sx0, a10));
                  float sx1 = 0.0f, r00 = 0.0f, r10 = 0.0f;
#pragma unroll
                  for (int q = 0; q < 4; ++q) {
                    const float4 xa = x4_0[8 + (2 * q)];
                    const float4 xb = x4_0[8 + (2 * q) + 1];
                    sx1 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    const std::uint32_t wq0 = (q == 0)   ? c0.v.hi.x
                                              : (q == 1) ? c0.v.hi.y
                                              : (q == 2) ? c0.v.hi.z
                                                         : c0.v.hi.w;
                    const std::uint32_t wq1 = (q == 0)   ? c1.v.hi.x
                                              : (q == 1) ? c1.v.hi.y
                                              : (q == 2) ? c1.v.hi.z
                                                         : c1.v.hi.w;
                    r00 += AffineDot8(wq0, xa, xb);
                    r10 += AffineDot8(wq1, xa, xb);
                  }
                  a00 = fmaf(__uint_as_float(sba0 & ~0xFFFFU), r00,
                             fmaf(__uint_as_float(sbb0 & ~0xFFFFU), sx1, a00));
                  a10 = fmaf(__uint_as_float(sba1 & ~0xFFFFU), r10,
                             fmaf(__uint_as_float(sbb1 & ~0xFFFFU), sx1, a10));
                }
                if (valid1) {
                  float sx0 = 0.0f, q01 = 0.0f, q11 = 0.0f;
#pragma unroll
                  for (int q = 0; q < 4; ++q) {
                    const float4 xa = x4_1[2 * q];
                    const float4 xb = x4_1[(2 * q) + 1];
                    sx0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    const std::uint32_t wq0 = (q == 0)   ? c0.v.lo.x
                                              : (q == 1) ? c0.v.lo.y
                                              : (q == 2) ? c0.v.lo.z
                                                         : c0.v.lo.w;
                    const std::uint32_t wq1 = (q == 0)   ? c1.v.lo.x
                                              : (q == 1) ? c1.v.lo.y
                                              : (q == 2) ? c1.v.lo.z
                                                         : c1.v.lo.w;
                    q01 += AffineDot8(wq0, xa, xb);
                    q11 += AffineDot8(wq1, xa, xb);
                  }
                  a01 = fmaf(__uint_as_float(sba0 << 16U), q01,
                             fmaf(__uint_as_float(sbb0 << 16U), sx0, a01));
                  a11 = fmaf(__uint_as_float(sba1 << 16U), q11,
                             fmaf(__uint_as_float(sbb1 << 16U), sx0, a11));
                  float sx1 = 0.0f, r01 = 0.0f, r11 = 0.0f;
#pragma unroll
                  for (int q = 0; q < 4; ++q) {
                    const float4 xa = x4_1[8 + (2 * q)];
                    const float4 xb = x4_1[8 + (2 * q) + 1];
                    sx1 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    const std::uint32_t wq0 = (q == 0)   ? c0.v.hi.x
                                              : (q == 1) ? c0.v.hi.y
                                              : (q == 2) ? c0.v.hi.z
                                                         : c0.v.hi.w;
                    const std::uint32_t wq1 = (q == 0)   ? c1.v.hi.x
                                              : (q == 1) ? c1.v.hi.y
                                              : (q == 2) ? c1.v.hi.z
                                                         : c1.v.hi.w;
                    r01 += AffineDot8(wq0, xa, xb);
                    r11 += AffineDot8(wq1, xa, xb);
                  }
                  a01 = fmaf(__uint_as_float(sba0 & ~0xFFFFU), r01,
                             fmaf(__uint_as_float(sbb0 & ~0xFFFFU), sx1, a01));
                  a11 = fmaf(__uint_as_float(sba1 & ~0xFFFFU), r11,
                             fmaf(__uint_as_float(sbb1 & ~0xFFFFU), sx1, a11));
                }
              } else {
                if (valid0) {
                  float sx = 0.0f, q00 = 0.0f, q10 = 0.0f;
#pragma unroll
                  for (int q = 0; q < 8; ++q) {
                    const float4 xa = x4_0[2 * q];
                    const float4 xb = x4_0[(2 * q) + 1];
                    sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    const std::uint32_t wq0 = (q == 0)   ? c0.v.lo.x
                                              : (q == 1) ? c0.v.lo.y
                                              : (q == 2) ? c0.v.lo.z
                                              : (q == 3) ? c0.v.lo.w
                                              : (q == 4) ? c0.v.hi.x
                                              : (q == 5) ? c0.v.hi.y
                                              : (q == 6) ? c0.v.hi.z
                                                         : c0.v.hi.w;
                    const std::uint32_t wq1 = (q == 0)   ? c1.v.lo.x
                                              : (q == 1) ? c1.v.lo.y
                                              : (q == 2) ? c1.v.lo.z
                                              : (q == 3) ? c1.v.lo.w
                                              : (q == 4) ? c1.v.hi.x
                                              : (q == 5) ? c1.v.hi.y
                                              : (q == 6) ? c1.v.hi.z
                                                         : c1.v.hi.w;
                    q00 += AffineDot8(wq0, xa, xb);
                    q10 += AffineDot8(wq1, xa, xb);
                  }
                  a00 = fmaf(__uint_as_float(sba0 << 16U), q00,
                             fmaf(__uint_as_float(sba0 & ~0xFFFFU), sx, a00));
                  a10 = fmaf(__uint_as_float(sba1 << 16U), q10,
                             fmaf(__uint_as_float(sba1 & ~0xFFFFU), sx, a10));
                }
                if (valid1) {
                  float sx = 0.0f, q01 = 0.0f, q11 = 0.0f;
#pragma unroll
                  for (int q = 0; q < 8; ++q) {
                    const float4 xa = x4_1[2 * q];
                    const float4 xb = x4_1[(2 * q) + 1];
                    sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    const std::uint32_t wq0 = (q == 0)   ? c0.v.lo.x
                                              : (q == 1) ? c0.v.lo.y
                                              : (q == 2) ? c0.v.lo.z
                                              : (q == 3) ? c0.v.lo.w
                                              : (q == 4) ? c0.v.hi.x
                                              : (q == 5) ? c0.v.hi.y
                                              : (q == 6) ? c0.v.hi.z
                                                         : c0.v.hi.w;
                    const std::uint32_t wq1 = (q == 0)   ? c1.v.lo.x
                                              : (q == 1) ? c1.v.lo.y
                                              : (q == 2) ? c1.v.lo.z
                                              : (q == 3) ? c1.v.lo.w
                                              : (q == 4) ? c1.v.hi.x
                                              : (q == 5) ? c1.v.hi.y
                                              : (q == 6) ? c1.v.hi.z
                                                         : c1.v.hi.w;
                    q01 += AffineDot8(wq0, xa, xb);
                    q11 += AffineDot8(wq1, xa, xb);
                  }
                  a01 = fmaf(__uint_as_float(sba0 << 16U), q01,
                             fmaf(__uint_as_float(sba0 & ~0xFFFFU), sx, a01));
                  a11 = fmaf(__uint_as_float(sba1 << 16U), q11,
                             fmaf(__uint_as_float(sba1 & ~0xFFFFU), sx, a11));
                }
              }
            } else {
              if (valid0) {
                const float sx0 = AffineSum32(x4_0);
                const float q00 = AffineDot32Half<kBits>(c0, 0, x4_0);
                const float q10 = AffineDot32Half<kBits>(c1, 0, x4_0);
                const float sx1 = AffineSum32(x4_0 + 8);
                const float r00 = AffineDot32Half<kBits>(c0, 1, x4_0 + 8);
                const float r10 = AffineDot32Half<kBits>(c1, 1, x4_0 + 8);
                if constexpr (kGrp32) {
                  a00 = fmaf(__uint_as_float(sba0 << 16U), q00,
                             fmaf(__uint_as_float(sbb0 << 16U), sx0, a00));
                  a10 = fmaf(__uint_as_float(sba1 << 16U), q10,
                             fmaf(__uint_as_float(sbb1 << 16U), sx0, a10));
                  a00 = fmaf(__uint_as_float(sba0 & ~0xFFFFU), r00,
                             fmaf(__uint_as_float(sbb0 & ~0xFFFFU), sx1, a00));
                  a10 = fmaf(__uint_as_float(sba1 & ~0xFFFFU), r10,
                             fmaf(__uint_as_float(sbb1 & ~0xFFFFU), sx1, a10));
                } else {
                  a00 = fmaf(__uint_as_float(sba0 << 16U), q00 + r00,
                             fmaf(__uint_as_float(sba0 & ~0xFFFFU), sx0 + sx1, a00));
                  a10 = fmaf(__uint_as_float(sba1 << 16U), q10 + r10,
                             fmaf(__uint_as_float(sba1 & ~0xFFFFU), sx0 + sx1, a10));
                }
              }
              if (valid1) {
                const float sx0 = AffineSum32(x4_1);
                const float q01 = AffineDot32Half<kBits>(c0, 0, x4_1);
                const float q11 = AffineDot32Half<kBits>(c1, 0, x4_1);
                const float sx1 = AffineSum32(x4_1 + 8);
                const float r01 = AffineDot32Half<kBits>(c0, 1, x4_1 + 8);
                const float r11 = AffineDot32Half<kBits>(c1, 1, x4_1 + 8);
                if constexpr (kGrp32) {
                  a01 = fmaf(__uint_as_float(sba0 << 16U), q01,
                             fmaf(__uint_as_float(sbb0 << 16U), sx0, a01));
                  a11 = fmaf(__uint_as_float(sba1 << 16U), q11,
                             fmaf(__uint_as_float(sbb1 << 16U), sx0, a11));
                  a01 = fmaf(__uint_as_float(sba0 & ~0xFFFFU), r01,
                             fmaf(__uint_as_float(sbb0 & ~0xFFFFU), sx1, a01));
                  a11 = fmaf(__uint_as_float(sba1 & ~0xFFFFU), r11,
                             fmaf(__uint_as_float(sbb1 & ~0xFFFFU), sx1, a11));
                } else {
                  a01 = fmaf(__uint_as_float(sba0 << 16U), q01 + r01,
                             fmaf(__uint_as_float(sba0 & ~0xFFFFU), sx0 + sx1, a01));
                  a11 = fmaf(__uint_as_float(sba1 << 16U), q11 + r11,
                             fmaf(__uint_as_float(sba1 & ~0xFFFFU), sx0 + sx1, a11));
                }
              }
            }
          }
        }
        const float rscale0 = (lane == 0U) ? RowScale(a.experts[e], row0) : 1.0f;
        const float rscale1 = (lane == 0U) ? RowScale(ops1[e], row1) : 1.0f;
        if (valid0) {
          const float v0 = reduce_sub(a00) * rscale0;
          const float v1 = reduce_sub(a10) * rscale1;
          if (lane == 0U) {
            const std::uint32_t out_r =
                (a.pair_out != nullptr) ? static_cast<std::uint32_t>(a.pair_out[m]) : m;
            if (out_r < a.y_rows) {
              const std::uint64_t y_off = (static_cast<std::uint64_t>(out_r) * a.y_stride) + pn;
              if constexpr (kGlu) {
                a.y[y_off] = GgmlFastSwiGlu(v0, v1);
              } else {
                a.y[y_off] = v0;
                if (has1) a.y[y_off + 1U] = v1;
              }
            }
          }
        }
        if (valid1) {
          const float v0 = reduce_sub(a01) * rscale0;
          const float v1 = reduce_sub(a11) * rscale1;
          if (lane == 0U) {
            const std::uint32_t pm = m + 1U;
            const std::uint32_t out_r =
                (a.pair_out != nullptr) ? static_cast<std::uint32_t>(a.pair_out[pm]) : pm;
            if (out_r < a.y_rows) {
              const std::uint64_t y_off = (static_cast<std::uint64_t>(out_r) * a.y_stride) + pn;
              if constexpr (kGlu) {
                a.y[y_off] = GgmlFastSwiGlu(v0, v1);
              } else {
                a.y[y_off] = v0;
                if (has1) a.y[y_off + 1U] = v1;
              }
            }
          }
        }
      }
    }
    DecodePdlLc();
    return;
  }

  for (std::uint32_t m = begin; m < end; m += static_cast<std::uint32_t>(kMaxCols)) {
    std::int32_t pr_arr[kMaxCols];
    int active_cols = 0;
#pragma unroll
    for (int col = 0; col < kMaxCols; ++col) {
      pr_arr[col] = -1;
      const std::uint32_t pm = m + static_cast<std::uint32_t>(col);
      if (pm < end) {
        const std::int32_t pr = a.pair_rows[pm];
        if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
          if (a.pair_out == nullptr || a.pair_out[pm] >= 0) {
            pr_arr[col] = pr;
            ++active_cols;
          }
        }
      }
    }
    if (active_cols == 0) continue;

    for (std::uint32_t pair = 0U; pair < 2U; ++pair) {
      const std::uint32_t pn = n0 + (kGlu ? pair : (pair * 2U));
      if (pn >= a.outputs) break;
      const bool has1 = kGlu || (pn + 1U < a.outputs);
      const std::uint32_t row0 = a.first + pn;
      const std::uint32_t row1 = kGlu ? (a.first2 + pn) : (a.first + (has1 ? (pn + 1U) : pn));

      float acc0[kMaxCols];
      float acc1[kMaxCols];
#pragma unroll
      for (int col = 0; col < kMaxCols; ++col) {
        acc0[col] = 0.0f;
        acc1[col] = 0.0f;
      }

      const auto accum_row_slow = [&](const Operand* ops, std::uint32_t row,
                                      float (&acc)[kMaxCols]) {
        if (lane >= groups64) return;
        for (std::uint32_t g = lane; g < groups64; g += kWidth) {
          Codes c;
          std::uint32_t sba = 0U, sbb = 0U;
          load_row_slow(ops, row, g, c, sba, sbb);
#pragma unroll
          for (int col = 0; col < kMaxCols; ++col) {
            if (pr_arr[col] < 0) continue;
            const auto* const x4 = reinterpret_cast<const float4*>(
                a.x + (static_cast<std::uint64_t>(pr_arr[col]) * a.x_stride) + (g << 6U));
            if constexpr (kBits == 4) {
              if constexpr (kGrp32) {
                float sx0 = 0.0f, q0 = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  const float4 xa = x4[2 * q];
                  const float4 xb = x4[(2 * q) + 1];
                  const std::uint32_t wq = (q == 0)   ? c.v.lo.x
                                           : (q == 1) ? c.v.lo.y
                                           : (q == 2) ? c.v.lo.z
                                                      : c.v.lo.w;
                  sx0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                  q0 += AffineDot8(wq, xa, xb);
                }
                acc[col] = fmaf(__uint_as_float(sba << 16U), q0,
                                fmaf(__uint_as_float(sbb << 16U), sx0, acc[col]));
                float sx1 = 0.0f, r0 = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  const float4 xa = x4[8 + (2 * q)];
                  const float4 xb = x4[8 + (2 * q) + 1];
                  const std::uint32_t wq = (q == 0)   ? c.v.hi.x
                                           : (q == 1) ? c.v.hi.y
                                           : (q == 2) ? c.v.hi.z
                                                      : c.v.hi.w;
                  sx1 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                  r0 += AffineDot8(wq, xa, xb);
                }
                acc[col] = fmaf(__uint_as_float(sba & ~0xFFFFU), r0,
                                fmaf(__uint_as_float(sbb & ~0xFFFFU), sx1, acc[col]));
              } else {
                float sx = 0.0f, q0 = 0.0f;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                  const float4 xa = x4[2 * q];
                  const float4 xb = x4[(2 * q) + 1];
                  const std::uint32_t wq = (q == 0)   ? c.v.lo.x
                                           : (q == 1) ? c.v.lo.y
                                           : (q == 2) ? c.v.lo.z
                                           : (q == 3) ? c.v.lo.w
                                           : (q == 4) ? c.v.hi.x
                                           : (q == 5) ? c.v.hi.y
                                           : (q == 6) ? c.v.hi.z
                                                      : c.v.hi.w;
                  sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                  q0 += AffineDot8(wq, xa, xb);
                }
                acc[col] = fmaf(__uint_as_float(sba << 16U), q0,
                                fmaf(__uint_as_float(sba & ~0xFFFFU), sx, acc[col]));
              }
            } else {
              const float sx0 = AffineSum32(x4);
              const float q0 = AffineDot32Half<kBits>(c, 0, x4);
              const float sx1 = AffineSum32(x4 + 8);
              const float r0 = AffineDot32Half<kBits>(c, 1, x4 + 8);
              if constexpr (kGrp32) {
                acc[col] = fmaf(__uint_as_float(sba << 16U), q0,
                                fmaf(__uint_as_float(sbb << 16U), sx0, acc[col]));
                acc[col] = fmaf(__uint_as_float(sba & ~0xFFFFU), r0,
                                fmaf(__uint_as_float(sbb & ~0xFFFFU), sx1, acc[col]));
              } else {
                acc[col] = fmaf(__uint_as_float(sba << 16U), q0 + r0,
                                fmaf(__uint_as_float(sba & ~0xFFFFU), sx0 + sx1, acc[col]));
              }
            }
          }
        }
      };
      accum_row_slow(a.experts, row0, acc0);
      if (has1) {
        accum_row_slow(kGlu ? a.experts2 : a.experts, row1, acc1);
      }

      const float rscale0 = (lane == 0U) ? RowScale(a.experts[e], row0) : 1.0f;
      const float rscale1 =
          (lane == 0U) ? RowScale(kGlu ? a.experts2[e] : a.experts[e], row1) : 1.0f;
#pragma unroll
      for (int col = 0; col < kMaxCols; ++col) {
        if (pr_arr[col] < 0) continue;
        const float v0 = reduce_sub(acc0[col]) * rscale0;
        const float v1 = reduce_sub(acc1[col]) * rscale1;
        if (lane == 0U) {
          const std::uint32_t pm = m + static_cast<std::uint32_t>(col);
          const std::uint32_t out_r =
              (a.pair_out != nullptr) ? static_cast<std::uint32_t>(a.pair_out[pm]) : pm;
          if (out_r < a.y_rows) {
            const std::uint64_t y_off = (static_cast<std::uint64_t>(out_r) * a.y_stride) + pn;
            if constexpr (kGlu) {
              a.y[y_off] = GgmlFastSwiGlu(v0, v1);
            } else {
              a.y[y_off] = v0;
              if (has1) a.y[y_off + 1U] = v1;
            }
          }
        }
      }
    }
  }
  DecodePdlLc();
}

template <bool kGlu, int kBits>
bool LaunchAffineGroupedVectorBits(const Args& a, cudaStream_t s) {
  const bool bf16_bias =
      (a.w.scale_type & kAffineScaleElement) == 2U && (a.w.scale_type & kAffineZeroPoint) == 0U &&
      (a.w.group == 32U || a.w.group == 64U) &&
      (!kGlu || ((a.w2.scale_type & kAffineScaleElement) == 2U &&
                 (a.w2.scale_type & kAffineZeroPoint) == 0U && a.w2.group == a.w.group));
  if (bf16_bias) {
    constexpr std::uint32_t kOuts256 = kGlu ? 2U : 4U;
    const bool grp32 = (a.w.group == 32U);
    const std::uint32_t width = (a.w.k <= 512U) ? 8U : (a.w.k <= 1024U) ? 16U : 32U;
    const dim3 grid(Blocks(a.outputs, (kAfGVec256Threads / width) * kOuts256), a.experts_count);
    const auto run256 = [&]<bool kG32, int kMaxCols>() -> bool {
      if (width == 8U) {
        return AffineLaunch<kAfGVec256Threads>(
            AffineGroupedVector256Kernel<kGlu, kG32, 8U, kMaxCols, kBits>, grid, 0U, s, 1U, a);
      }
      if (width == 16U) {
        return AffineLaunch<kAfGVec256Threads>(
            AffineGroupedVector256Kernel<kGlu, kG32, 16U, kMaxCols, kBits>, grid, 0U, s, 1U, a);
      }
      return AffineLaunch<kAfGVec256Threads>(
          AffineGroupedVector256Kernel<kGlu, kG32, 32U, kMaxCols, kBits>, grid, 0U, s, 1U, a);
    };
    if (grp32) {
      if (a.rows <= 1U) return run256.template operator()<true, 1>();
      if (a.rows == 2U) return run256.template operator()<true, 2>();
      return run256.template operator()<true, 4>();
    }
    if (a.rows <= 1U) return run256.template operator()<false, 1>();
    if (a.rows == 2U) return run256.template operator()<false, 2>();
    return run256.template operator()<false, 4>();
  }
  constexpr std::uint32_t kOuts = kGlu ? 1U : 2U;
  const bool sub16 = (a.w.k < 1024U);
  const dim3 grid(Blocks(a.outputs, (kAfGVecThreads / (sub16 ? 16U : 32U)) * kOuts),
                  a.experts_count);
  const auto run = [&]<int kMaxCols>() -> bool {
    if (sub16) {
      return AffineLaunch<kAfGVecThreads>(AffineGroupedVectorKernel<kGlu, true, kMaxCols, kBits>,
                                          grid, 0U, s, 1U, a);
    }
    return AffineLaunch<kAfGVecThreads>(AffineGroupedVectorKernel<kGlu, false, kMaxCols, kBits>,
                                        grid, 0U, s, 1U, a);
  };
  if (a.rows <= 1U) return run.template operator()<1>();
  if (a.rows == 2U) return run.template operator()<2>();
  return run.template operator()<4>();
}

template <bool kGlu>
bool LaunchAffineGroupedVector(const Args& a, cudaStream_t s) {
  if (a.x == nullptr || (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U ||
      (a.x_stride & 3U) != 0U) {
    return false;
  }
  if constexpr (kGlu) {
    if (a.w2.bits != a.w.bits) return false;
  }
  switch (a.w.bits) {
    case 4U:
      return LaunchAffineGroupedVectorBits<kGlu, 4>(a, s);
    case 5U:
      return LaunchAffineGroupedVectorBits<kGlu, 5>(a, s);
    case 6U:
      return LaunchAffineGroupedVectorBits<kGlu, 6>(a, s);
    case 8U:
      return LaunchAffineGroupedVectorBits<kGlu, 8>(a, s);
    default:
      return false;
  }
}

Status LaunchAffineGrouped(const Args& a, Stream stream) {
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool bf16_out = a.y_bf16 != nullptr;
  if (bf16_in || bf16_out) {
    if (a.tile_rows != 64 || !AffineGroupedPipeFits(a.w)) {
      return std::unexpected(
          "grouped: BF16 input/output requires 4/5/6/8-bit bias-mode BF16 affine at 64-row tiles");
    }
    auto* const s = static_cast<cudaStream_t>(stream);
    bool launched = false;
    if (bf16_in && bf16_out) {
      launched = LaunchAffineGroupedPipeInst<false, true, true>(a, s);
    } else if (bf16_in) {
      launched = LaunchAffineGroupedPipeInst<false, true, false>(a, s);
    } else {
      launched = LaunchAffineGroupedPipeInst<false, false, true>(a, s);
    }
    if (!launched) {
      return std::unexpected("grouped: device lacks required shared memory for BF16 affine pipe");
    }
    return Launched("llmp.decode.grouped");
  }
  if ((a.w.scale_type & kAffineF16Tiles) != 0) return LaunchGrouped<AffineSplitF16>(a, stream);
  if (a.rows >= 1 && a.rows <= 4 && !a.grouped_vector &&
      a.rows <= GroupedVectorRowsOf<AffineSplit>(a.w.k) && AffineGroupedVectorFits(a.w)) {
    if (LaunchAffineGroupedVector<false>(a, static_cast<cudaStream_t>(stream))) {
      return Launched("llmp.decode.grouped");
    }
  }
  if (a.tile_rows == 64 &&
      !(a.rows >= 1 && a.rows <= 4 &&
        (a.grouped_vector || a.rows <= GroupedVectorRowsOf<AffineSplit>(a.w.k))) &&
      PipeTaken(a.tile_form, true, VectorOutsDevice()) && AffineGroupedPipeFits(a.w)) {
    if (LaunchAffineGroupedPipeInst<false, false, false>(a, static_cast<cudaStream_t>(stream))) {
      return Launched("llmp.decode.grouped");
    }
  }
  return LaunchGrouped<AffineSplit>(a, stream);
}
Status LaunchAffineGroupedGlu(const Args& a, Stream stream) {
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool bf16_out = a.y_bf16 != nullptr;
  if (bf16_in || bf16_out) {
    if (a.tile_rows != 64 || a.experts2 == nullptr || a.glu != 0 || !AffineGroupedPipeFits(a.w) ||
        !AffineGroupedPipeFits(a.w2) || a.w2.bits != a.w.bits || a.w2.group != a.w.group ||
        a.w2.k != a.w.k) {
      return std::unexpected(
          "grouped glu: BF16 input/output requires 4/5/6/8-bit bias-mode BF16 affine SwiGLU at "
          "64-row tiles");
    }
    auto* const s = static_cast<cudaStream_t>(stream);
    bool launched = false;
    if (bf16_in && bf16_out) {
      launched = LaunchAffineGroupedPipeInst<true, true, true>(a, s);
    } else if (bf16_in) {
      launched = LaunchAffineGroupedPipeInst<true, true, false>(a, s);
    } else {
      launched = LaunchAffineGroupedPipeInst<true, false, true>(a, s);
    }
    if (!launched) {
      return std::unexpected(
          "grouped glu: device lacks required shared memory for BF16 affine pipe");
    }
    return Launched("llmp.decode.grouped_glu");
  }
  if ((a.w.scale_type & kAffineF16Tiles) != 0) return LaunchGroupedGlu<AffineSplitF16>(a, stream);
  if (a.rows >= 1 && a.rows <= 4 && a.experts2 != nullptr && a.glu == 0 && !a.grouped_vector &&
      a.rows <= GroupedVectorRowsOf<AffineSplit>(a.w.k) && AffineGroupedVectorFits(a.w) &&
      AffineGroupedVectorFits(a.w2) && a.w2.bits == a.w.bits) {
    if (LaunchAffineGroupedVector<true>(a, static_cast<cudaStream_t>(stream))) {
      return Launched("llmp.decode.grouped_glu");
    }
  }
  if (a.rows >= 1 && a.rows <= 4 && a.experts2 != nullptr && a.glu == 0 &&
      (a.grouped_vector || a.rows <= GroupedVectorRowsOf<AffineSplit>(a.w.k))) {
    return LaunchGroupedGlu<AffineSplit>(a, stream);
  }
  if (a.tile_rows == 64 && a.experts2 != nullptr && a.glu == 0 && AffineGroupedPipeFits(a.w) &&
      AffineGroupedPipeFits(a.w2) && a.w2.bits == a.w.bits && a.w2.group == a.w.group &&
      a.w2.k == a.w.k) {
    if (LaunchAffineGroupedPipeInst<true, false, false>(a, static_cast<cudaStream_t>(stream))) {
      return Launched("llmp.decode.grouped_glu");
    }
  }
  return LaunchGroupedGlu<AffineSplit>(a, stream);
}

Status LaunchAffineGroupedCombine(const Args& a, Stream stream) {
  if (a.tile_rows != 64 || !AffineGroupedPipeFits(a.w) || a.y == nullptr || a.y_bf16 != nullptr ||
      a.combine_used == 0 || a.combine_weights == nullptr) {
    return std::unexpected(
        "grouped combine: requires 4/5/6/8-bit bias-mode affine at 64-row tiles");
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint64_t total_elems = static_cast<std::uint64_t>(a.y_rows) * a.outputs;
  if (a.combine_shared != nullptr) {
    const std::uint64_t total4 = (total_elems + 3ULL) / 4ULL;
    constexpr std::uint32_t kInitThreads = 256U;
    const std::uint32_t blocks =
        static_cast<std::uint32_t>((total4 + kInitThreads - 1ULL) / kInitThreads);
    if (blocks > 0U) {
      AffineMoeCombineInitKernel<<<blocks, kInitThreads, 0, s>>>(
          a.combine_shared, a.combine_shared_gate, a.y, a.outputs, a.y_stride, total_elems);
    }
  } else {
    const cudaError_t err =
        (a.y_stride == a.outputs)
            ? cudaMemsetAsync(a.y, 0, total_elems * sizeof(float), s)
            : cudaMemset2DAsync(a.y, static_cast<std::size_t>(a.y_stride) * sizeof(float), 0,
                                static_cast<std::size_t>(a.outputs) * sizeof(float), a.y_rows, s);
    if (err != cudaSuccess) {
      return std::unexpected(
          std::format("grouped combine: cudaMemsetAsync failed: {}", cudaGetErrorString(err)));
    }
  }
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool launched = bf16_in ? LaunchAffineGroupedPipeInst<false, true, false, true>(a, s)
                                : LaunchAffineGroupedPipeInst<false, false, false, true>(a, s);
  if (!launched) {
    return std::unexpected("grouped combine: device lacks required shared memory for affine pipe");
  }
  return Launched("llmp.decode.grouped_combine");
}

constexpr DecoderKernels AffineSplitKernels() {
  DecoderKernels k = KernelsOf<AffineSplit>();
  k.by_template[static_cast<int>(Template::kVector)] = &LaunchAffineVector<false>;
  k.by_template[static_cast<int>(Template::kVectorGlu)] = &LaunchAffineVector<true>;
  k.by_template[static_cast<int>(Template::kMatrix)] = &LaunchAffineMatrix<true>;
  k.by_template[static_cast<int>(Template::kMatrixFma)] = &LaunchAffineMatrix<false>;
  k.by_template[static_cast<int>(Template::kGrouped)] = &LaunchAffineGrouped;
  k.by_template[static_cast<int>(Template::kGroupedGlu)] = &LaunchAffineGroupedGlu;
  k.by_template[static_cast<int>(Template::kGroupedCombine)] = &LaunchAffineGroupedCombine;
  return k;
}
constexpr DecoderKernels kAffine = AffineSplitKernels();
// The permuted decoder's own kernel is the row gather (it places each value
// at its column); its products run AffineSplit over a gathered input.
constexpr DecoderKernels PermutedKernels() {
  DecoderKernels k{};
  k.by_template[static_cast<int>(Template::kRows)] = &LaunchRows<AffinePermuted>;
  return k;
}
constexpr DecoderKernels kAffinePermuted = PermutedKernels();

__global__ void __launch_bounds__(256) GatherColumnsKernel(const GatherColumnsArgs a) {
  for (std::uint32_t t = blockIdx.y; t < a.rows; t += gridDim.y) {
    const float* x = a.x + (static_cast<std::uint64_t>(t) * a.x_stride);
    float* out = a.out + (static_cast<std::uint64_t>(t) * a.k);
    for (std::uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < a.k;
         i += gridDim.x * blockDim.x) {
      const std::uint32_t c = __ldg(a.order + i);
      out[i] = c < a.k ? __ldg(x + c) : 0.0f;  // an entry past K reads 0
    }
  }
}

__global__ void __launch_bounds__(256) GatherPairsKernel(const GatherPairsArgs a) {
  const std::uint32_t e = blockIdx.y;
  // Coherent non-__ldg loads for producer-written offsets/pair_rows/pair_out/x per RE-069.
  const std::int32_t lo = a.offsets[e];
  const std::int32_t hi = a.offsets[e + 1];
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  const Operand& w = a.experts[e];
  const bool valid = w.k == a.k && w.input_order != nullptr;
  for (std::uint32_t p = begin + blockIdx.x; p < end; p += gridDim.x) {
    const std::int32_t r = __ldg(a.pair_rows + p);
    const bool ok = valid && r >= 0 && static_cast<std::uint32_t>(r) < a.x_rows;
    if (threadIdx.x == 0) a.out_rows[p] = ok ? static_cast<std::int32_t>(p) : -1;
    if (!ok) continue;
    const float* x = a.x + (static_cast<std::uint64_t>(r) * a.x_stride);
    float* out = a.out + (static_cast<std::uint64_t>(p) * a.k);
    for (std::uint32_t i = threadIdx.x; i < a.k; i += blockDim.x) {
      const std::uint32_t c = __ldg(w.input_order + i);
      out[i] = c < a.k ? __ldg(x + c) : 0.0f;
    }
  }
}

__device__ __forceinline__ uint4 LoadDequantCode128(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint4 out;
  asm volatile("ld.global.cs.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
               : "l"(ptr));
  return out;
#else
  return __ldcs(reinterpret_cast<const uint4*>(ptr));
#endif
}

template <class T>
__global__ void __launch_bounds__(256)
    DequantAffine4RowsKernel(const DequantRowsArgs a, const std::uint32_t group_shift,
                             const std::uint64_t zero_row) {
  const std::uint32_t chunks = a.w.k >> 5U;  // 32 weights (16 bytes) per thread
  const std::uint32_t tx = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (tx >= chunks) return;
  const std::uint32_t g = (tx << 5U) >> group_shift;
  const std::uint8_t scale_elem = a.w.scale_type & kAffineScaleElement;
  const std::uint32_t scale_stride = (scale_elem == 3U) ? 4U : 2U;
  const bool zero_point = (a.w.scale_type & kAffineZeroPoint) != 0U;
  const bool fractional_offset = (a.w.scale_type & kAffineFractionalOffset) != 0U;
  T* const out = static_cast<T*>(a.out);
  for (std::uint32_t r = blockIdx.y; r < a.rows; r += gridDim.y) {
    const std::uint32_t row = a.first + r;
    const std::uint64_t s_row_off =
        static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(a.w.scale_row_bytes);
    const float s = AffineScalar(
        AffineScalarBits(a.w.scales + s_row_off + (static_cast<std::uint64_t>(g) * scale_stride),
                         scale_elem),
        scale_elem);
    std::int32_t z = 0;
    float b = 0.0f;
    if (zero_point) {
      if (a.w.biases == nullptr) {
        z = 8;
      } else {
        const std::uint32_t zb =
            __ldg(a.w.biases + (static_cast<std::uint64_t>(row) * zero_row) + (g >> 1U));
        z = static_cast<std::int32_t>((g & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U));
      }
    } else if (a.w.biases != nullptr) {
      b = AffineScalar(
          AffineScalarBits(a.w.biases + s_row_off + (static_cast<std::uint64_t>(g) * scale_stride),
                           scale_elem),
          scale_elem);
    }
    const uint4 codes =
        LoadDequantCode128(a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes) +
                           (static_cast<std::uint64_t>(tx) << 4U));
    const std::uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
    auto* const dst = reinterpret_cast<uint4*>(out + (static_cast<std::uint64_t>(r) * a.w.k) +
                                               (static_cast<std::uint64_t>(tx) << 5U));
    const auto pack_word = [&](std::uint32_t w) -> uint4 {
      std::uint32_t p[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t byte_val = (w >> (8 * i)) & 0xFFU;
        const std::uint32_t q0 = byte_val & 15U;
        const std::uint32_t q1 = byte_val >> 4U;
        const float v0 = zero_point ? (s * static_cast<float>(static_cast<std::int32_t>(q0) - z))
                                    : (fractional_offset ? (static_cast<float>(q0) + b) * s
                                                         : fmaf(s, static_cast<float>(q0), b));
        const float v1 = zero_point ? (s * static_cast<float>(static_cast<std::int32_t>(q1) - z))
                                    : (fractional_offset ? (static_cast<float>(q1) + b) * s
                                                         : fmaf(s, static_cast<float>(q1), b));
        p[i] = decode::PackPair<T>(FromFloat<T>(v0), FromFloat<T>(v1));
      }
      return make_uint4(p[0], p[1], p[2], p[3]);
    };
    dst[0] = pack_word(words[0]);
    dst[1] = pack_word(words[1]);
    dst[2] = pack_word(words[2]);
    dst[3] = pack_word(words[3]);
  }
}

__global__ void __launch_bounds__(256) DequantNvfp4GgmlBlocksKernel(const DequantRowsArgs a) {
  const std::uint32_t blocks_per_row = a.w.k / kGgmlNvfp4Block;
  const std::uint32_t bx = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (bx >= blocks_per_row) return;
  auto* const out = static_cast<__nv_bfloat16*>(a.out);
  for (std::uint32_t r = blockIdx.y; r < a.rows; r += gridDim.y) {
    const std::uint32_t row = a.first + r;
    const std::uint8_t* const blk = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes) +
                                    (static_cast<std::uint64_t>(bx) * kGgmlNvfp4BlockBytes);
    const std::uint32_t sc = __ldg(reinterpret_cast<const std::uint32_t*>(blk));
#if defined(LLMP_PRECISION_E2M1_CVT)
    __half2 s_all[4];
    constexpr std::uint32_t kSignBits = (0x80U << 24U) | (0x80U << 16U) | (0x80U << 8U) | 0x80U;
    if ((sc & kSignBits) == 0U) {
      const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(sc), __NV_E4M3);
      const __half2_raw hi =
          __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(sc >> 16U), __NV_E4M3);
      s_all[0] = __half2(__half2_raw{lo.x, lo.x});
      s_all[1] = __half2(__half2_raw{lo.y, lo.y});
      s_all[2] = __half2(__half2_raw{hi.x, hi.x});
      s_all[3] = __half2(__half2_raw{hi.y, hi.y});
    } else {
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        s_all[sub] = __float2half2_rn(Ue4m3((sc >> (sub * 8)) & 0xFFU));
      }
    }
#endif
    auto* const dst = reinterpret_cast<uint4*>(out + (static_cast<std::uint64_t>(r) * a.w.k) +
                                               (static_cast<std::uint64_t>(bx) * kGgmlNvfp4Block));
    const auto* const words = reinterpret_cast<const std::uint32_t*>(blk + 4U);
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const std::uint32_t w0 = __ldg(words + (sub * 2));
      const std::uint32_t w1 = __ldg(words + (sub * 2) + 1);
      float lo_v[8];
      float hi_v[8];
#if defined(LLMP_PRECISION_E2M1_CVT)
      const __half2 s2 = s_all[sub];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f0 = __half22float2(__hmul2(precision::E2m1x2((w0 >> (8 * j)) & 0xFFU), s2));
        lo_v[j] = f0.x;
        hi_v[j] = f0.y;
        const float2 f1 = __half22float2(__hmul2(precision::E2m1x2((w1 >> (8 * j)) & 0xFFU), s2));
        lo_v[j + 4] = f1.x;
        hi_v[j + 4] = f1.y;
      }
#else
      const float s = Ue4m3((sc >> (sub * 8)) & 0xFFU);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const std::uint32_t b0 = (w0 >> (8 * j)) & 0xFFU;
        lo_v[j] = E2m1(b0 & 15U) * s;
        hi_v[j] = E2m1(b0 >> 4U) * s;
        const std::uint32_t b1 = (w1 >> (8 * j)) & 0xFFU;
        lo_v[j + 4] = E2m1(b1 & 15U) * s;
        hi_v[j + 4] = E2m1(b1 >> 4U) * s;
      }
#endif
      const auto pack2 = [](float a0, float a1) -> std::uint32_t {
        const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(a0, a1));
        std::uint32_t u = 0U;
        std::memcpy(&u, &b2, sizeof(u));
        return u;
      };
      dst[sub * 2] = make_uint4(pack2(lo_v[0], lo_v[1]), pack2(lo_v[2], lo_v[3]),
                                pack2(lo_v[4], lo_v[5]), pack2(lo_v[6], lo_v[7]));
      dst[(sub * 2) + 1] = make_uint4(pack2(hi_v[0], hi_v[1]), pack2(hi_v[2], hi_v[3]),
                                      pack2(hi_v[4], hi_v[5]), pack2(hi_v[6], hi_v[7]));
    }
  }
}

template <bool kAtoms>
__global__ void __launch_bounds__(256) DequantNvfp4PackedKernel(const DequantRowsArgs a) {
  const std::uint32_t segs = a.w.k / kSegment;
  const std::uint32_t seg = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (seg >= segs) return;
  auto* const out = static_cast<__nv_bfloat16*>(a.out);
  for (std::uint32_t r = blockIdx.y; r < a.rows; r += gridDim.y) {
    const std::uint32_t row = a.first + r;
    const float ts = a.w.tensor_scale != nullptr
                         ? (a.w.rows_per_scale > 0U ? RowScale(a.w, row) : __ldg(a.w.tensor_scale))
                         : 1.0f;
    const std::uint32_t sb =
        kAtoms ? Byte(a.w.scales + AtomOffset(row, seg, segs))
               : Byte(a.w.scales + (static_cast<std::uint64_t>(row) * segs) + seg);
    const uint2 c = __ldg(reinterpret_cast<const uint2*>(
        a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes) +
        (static_cast<std::uint64_t>(seg) * 8U)));
    const auto pack2 = [](float a0, float a1) -> std::uint32_t {
      const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(a0, a1));
      std::uint32_t u = 0U;
      std::memcpy(&u, &b2, sizeof(u));
      return u;
    };
    std::uint32_t p[8];
#if defined(LLMP_PRECISION_E2M1_CVT)
    __half2 s2;
    if ((sb & 0x80U) == 0U) {
      const __half_raw sh = __nv_cvt_fp8_to_halfraw(static_cast<unsigned char>(sb), __NV_E4M3);
      s2 = __half2(__half2_raw{sh.x, sh.x});
    } else {
      s2 = __float2half2_rn(Ue4m3(sb));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(__hmul2(precision::E2m1x2((c.x >> (8 * i)) & 0xFFU), s2));
      p[i] = pack2(f.x * ts, f.y * ts);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(__hmul2(precision::E2m1x2((c.y >> (8 * i)) & 0xFFU), s2));
      p[4 + i] = pack2(f.x * ts, f.y * ts);
    }
#else
    const float sb_f = Ue4m3(sb);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t pair = (c.x >> (8 * i)) & 0xFFU;
      p[i] = pack2((E2m1(pair & 15U) * sb_f) * ts, (E2m1(pair >> 4U) * sb_f) * ts);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t pair = (c.y >> (8 * i)) & 0xFFU;
      p[4 + i] = pack2((E2m1(pair & 15U) * sb_f) * ts, (E2m1(pair >> 4U) * sb_f) * ts);
    }
#endif
    auto* const dst = reinterpret_cast<uint4*>(out + (static_cast<std::uint64_t>(r) * a.w.k) +
                                               (static_cast<std::uint64_t>(seg) * kSegment));
    dst[0] = make_uint4(p[0], p[1], p[2], p[3]);
    dst[1] = make_uint4(p[4], p[5], p[6], p[7]);
  }
}

template <class T, class D>
__global__ void __launch_bounds__(256) DequantRowsKernel(const DequantRowsArgs a) {
  const std::uint32_t segs = a.w.k / kSegment;
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * segs;
  T* out = static_cast<T*>(a.out);
  for (std::uint64_t i = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       i < total; i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    const auto r = static_cast<std::uint32_t>(i / segs);
    const auto seg = static_cast<std::uint32_t>(i % segs);
    Values v;
    const std::uint32_t row = a.first + r;
    D::Load(a.w, row, seg, v);
    union {
      T h[kSegment];
      uint4 q[2];
    } packed;
    if constexpr (!PreScaledRowScale<D>::value) {
      if (a.w.tensor_scale != nullptr) {
        const float scale = RowScale(a.w, row);
#pragma unroll
        for (std::uint32_t j = 0; j < kSegment; ++j) packed.h[j] = FromFloat<T>(v[j] * scale);
      } else {
#pragma unroll
        for (std::uint32_t j = 0; j < kSegment; ++j) packed.h[j] = FromFloat<T>(v[j]);
      }
    } else {
#pragma unroll
      for (std::uint32_t j = 0; j < kSegment; ++j) packed.h[j] = FromFloat<T>(v[j]);
    }
    auto* o = reinterpret_cast<uint4*>(out + (static_cast<std::uint64_t>(r) * a.w.k) +
                                       (static_cast<std::uint64_t>(seg) * kSegment));
    o[0] = packed.q[0];
    o[1] = packed.q[1];
  }
}

template <class T>
__global__ void __launch_bounds__(256) ConvertInputPermutedKernel(const ConvertInputArgs a) {
  extern __shared__ std::uint16_t smem[];
  auto* const out = static_cast<T*>(a.out);
  const bool vec4_in = (a.k & 3U) == 0U && (a.x_stride & 3U) == 0U &&
                       ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) == 0U);
  const bool vec8_out = (a.k & 7U) == 0U &&
                        ((reinterpret_cast<std::uintptr_t>(a.order) & 15U) == 0U) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 15U) == 0U);
  for (std::uint32_t t = blockIdx.x; t < a.rows; t += gridDim.x) {
    const float* const x = a.x + (static_cast<std::uint64_t>(t) * a.x_stride);
    if (vec4_in) {
      const std::uint32_t n4 = a.k >> 2U;
      const auto* const x4 = reinterpret_cast<const float4*>(x);
      auto* const s2 = reinterpret_cast<uint2*>(smem);
      for (std::uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = __ldg(x4 + i);
        s2[i] = make_uint2(decode::PackPair<T>(v.x, v.y), decode::PackPair<T>(v.z, v.w));
      }
    } else {
      for (std::uint32_t i = threadIdx.x; i < a.k; i += blockDim.x) {
        const T v = FromFloat<T>(__ldg(x + i));
        std::uint16_t bits = 0U;
        std::memcpy(&bits, &v, sizeof(bits));
        smem[i] = bits;
      }
    }
    __syncthreads();
    T* const o = out + (static_cast<std::uint64_t>(t) * a.k);
    if (vec8_out) {
      const std::uint32_t n8 = a.k >> 3U;
      const auto* const ord4 = reinterpret_cast<const uint4*>(a.order);
      auto* const o4 = reinterpret_cast<uint4*>(o);
      const auto load_s = [&](std::uint32_t c) -> std::uint32_t {
        return c < a.k ? static_cast<std::uint32_t>(smem[c]) : 0U;
      };
      for (std::uint32_t i = threadIdx.x; i < n8; i += blockDim.x) {
        const uint4 ord0 = __ldg(ord4 + (i * 2U));
        const uint4 ord1 = __ldg(ord4 + (i * 2U) + 1U);
        const std::uint32_t p0 = load_s(ord0.x) | (load_s(ord0.y) << 16U);
        const std::uint32_t p1 = load_s(ord0.z) | (load_s(ord0.w) << 16U);
        const std::uint32_t p2 = load_s(ord1.x) | (load_s(ord1.y) << 16U);
        const std::uint32_t p3 = load_s(ord1.z) | (load_s(ord1.w) << 16U);
        o4[i] = make_uint4(p0, p1, p2, p3);
      }
    } else {
      auto* const o16 = reinterpret_cast<std::uint16_t*>(o);
      for (std::uint32_t i = threadIdx.x; i < a.k; i += blockDim.x) {
        const std::uint32_t c = __ldg(a.order + i);
        o16[i] = c < a.k ? smem[c] : std::uint16_t{0};
      }
    }
    if (t + gridDim.x < a.rows) __syncthreads();
  }
}

template <class T>
std::uint32_t ConvertPermutedOptin() {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0U;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v != 0) return v > 0 ? static_cast<std::uint32_t>(v) : 0U;
  }
  int optin = 0;
  const bool ok =
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
          cudaSuccess &&
      optin > 0 &&
      cudaFuncSetAttribute(ConvertInputPermutedKernel<T>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, optin) == cudaSuccess;
  if (device < 16) cache[device].store(ok ? optin : -1, std::memory_order_relaxed);
  return ok ? static_cast<std::uint32_t>(optin) : 0U;
}

__global__ void __launch_bounds__(256) PermuteBf16InputKernel(const PermuteBf16InputArgs a) {
  extern __shared__ std::uint16_t smem[];
  const auto* const in = static_cast<const std::uint16_t*>(a.x);
  auto* const out = static_cast<std::uint16_t*>(a.out);
  const bool vec8_in = (a.k & 7U) == 0U && ((reinterpret_cast<std::uintptr_t>(in) & 15U) == 0U);
  const bool vec8_out = (a.k & 7U) == 0U &&
                        ((reinterpret_cast<std::uintptr_t>(a.order) & 15U) == 0U) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 15U) == 0U);
  for (std::uint32_t t = blockIdx.x; t < a.rows; t += gridDim.x) {
    const std::uint16_t* const x = in + (static_cast<std::uint64_t>(t) * a.k);
    if (vec8_in) {
      const std::uint32_t n8 = a.k >> 3U;
      const auto* const x4 = reinterpret_cast<const uint4*>(x);
      auto* const s4 = reinterpret_cast<uint4*>(smem);
      for (std::uint32_t i = threadIdx.x; i < n8; i += blockDim.x) {
        s4[i] = __ldg(x4 + i);
      }
    } else {
      for (std::uint32_t i = threadIdx.x; i < a.k; i += blockDim.x) {
        smem[i] = __ldg(x + i);
      }
    }
    __syncthreads();
    std::uint16_t* const o = out + (static_cast<std::uint64_t>(t) * a.k);
    if (vec8_out) {
      const std::uint32_t n8 = a.k >> 3U;
      const auto* const ord4 = reinterpret_cast<const uint4*>(a.order);
      auto* const o4 = reinterpret_cast<uint4*>(o);
      const auto load_s = [&](std::uint32_t c) -> std::uint32_t {
        return c < a.k ? static_cast<std::uint32_t>(smem[c]) : 0U;
      };
      for (std::uint32_t i = threadIdx.x; i < n8; i += blockDim.x) {
        const uint4 ord0 = __ldg(ord4 + (i * 2U));
        const uint4 ord1 = __ldg(ord4 + (i * 2U) + 1U);
        const std::uint32_t p0 = load_s(ord0.x) | (load_s(ord0.y) << 16U);
        const std::uint32_t p1 = load_s(ord0.z) | (load_s(ord0.w) << 16U);
        const std::uint32_t p2 = load_s(ord1.x) | (load_s(ord1.y) << 16U);
        const std::uint32_t p3 = load_s(ord1.z) | (load_s(ord1.w) << 16U);
        o4[i] = make_uint4(p0, p1, p2, p3);
      }
    } else {
      for (std::uint32_t i = threadIdx.x; i < a.k; i += blockDim.x) {
        const std::uint32_t c = __ldg(a.order + i);
        o[i] = c < a.k ? smem[c] : std::uint16_t{0};
      }
    }
    if (t + gridDim.x < a.rows) __syncthreads();
  }
}

std::uint32_t PermuteBf16Optin() {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0U;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v != 0) return v > 0 ? static_cast<std::uint32_t>(v) : 0U;
  }
  int optin = 0;
  const bool ok =
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
          cudaSuccess &&
      optin > 0 &&
      cudaFuncSetAttribute(PermuteBf16InputKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           optin) == cudaSuccess;
  if (device < 16) cache[device].store(ok ? optin : -1, std::memory_order_relaxed);
  return ok ? static_cast<std::uint32_t>(optin) : 0U;
}

__global__ void __launch_bounds__(256) PermuteBf16InputDirectKernel(const PermuteBf16InputArgs a) {
  const auto* const in = static_cast<const std::uint16_t*>(a.x);
  auto* const out = static_cast<std::uint16_t*>(a.out);
  for (std::uint32_t t = blockIdx.y; t < a.rows; t += gridDim.y) {
    const std::uint16_t* const x = in + (static_cast<std::uint64_t>(t) * a.k);
    std::uint16_t* const o = out + (static_cast<std::uint64_t>(t) * a.k);
    for (std::uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < a.k;
         i += gridDim.x * blockDim.x) {
      const std::uint32_t c = __ldg(a.order + i);
      o[i] = c < a.k ? __ldg(x + c) : std::uint16_t{0};
    }
  }
}

template <class T>
__global__ void __launch_bounds__(256) ConvertInputKernel(const ConvertInputArgs a) {
  T* out = static_cast<T*>(a.out);
  const bool vec4 = a.order == nullptr && (a.k & 3U) == 0U && (a.x_stride & 3U) == 0U &&
                    ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) == 0U) &&
                    ((reinterpret_cast<std::uintptr_t>(out) & 7U) == 0U);
  for (std::uint32_t t = blockIdx.y; t < a.rows; t += gridDim.y) {
    const float* x = a.x + (static_cast<std::uint64_t>(t) * a.x_stride);
    T* o = out + (static_cast<std::uint64_t>(t) * a.k);
    if (vec4) {
      const std::uint32_t n4 = a.k >> 2U;
      const auto* x4 = reinterpret_cast<const float4*>(x);
      auto* o2 = reinterpret_cast<uint2*>(o);
      for (std::uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < n4;
           i += gridDim.x * blockDim.x) {
        const float4 v = __ldg(x4 + i);
        o2[i] = make_uint2(decode::PackPair<T>(v.x, v.y), decode::PackPair<T>(v.z, v.w));
      }
    } else {
      for (std::uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < a.k;
           i += gridDim.x * blockDim.x) {
        const std::uint32_t c = a.order != nullptr ? __ldg(a.order + i) : i;
        o[i] = FromFloat<T>(c < a.k ? __ldg(x + c) : 0.0f);
      }
    }
  }
}

}  // namespace

Status LaunchDequantRows(const DequantRowsArgs& a, Stream stream) {
  if (a.rows == 0 || a.w.k == 0) return {};
  if (a.decoder == DecoderId::kQ1_0Blocks || a.decoder == DecoderId::kPq2_0Blocks) {
    return LaunchDequantRowsIq1(a, stream);
  }
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * (a.w.k / kSegment);
  const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>((total + 255U) / 256U, 65535U));
  auto* s = static_cast<cudaStream_t>(stream);
  if (a.decoder == DecoderId::kNvfp4GgmlBlocks) {
    if (a.f16) return std::unexpected("dequant rows: GGML NVFP4 decodes to BF16 only");
    if (a.w.tensor_scale == nullptr && (a.w.k % kGgmlNvfp4Block) == 0U &&
        (reinterpret_cast<std::uintptr_t>(a.w.data) & 3U) == 0U && (a.w.row_bytes & 3U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(a.out) & 15U) == 0U) {
      const std::uint32_t blocks_per_row = a.w.k / kGgmlNvfp4Block;
      const dim3 grid((blocks_per_row + 255U) / 256U, min(a.rows, 65535U));
      DequantNvfp4GgmlBlocksKernel<<<grid, 256, 0, s>>>(a);
    } else {
      DequantRowsKernel<__nv_bfloat16, Nvfp4GgmlBlocks><<<blocks, 256, 0, s>>>(a);
    }
  } else if (a.decoder == DecoderId::kNvfp4Split) {
    if (a.f16) return std::unexpected("dequant rows: split NVFP4 decodes to BF16 only");
    if ((a.w.k % kSegment) == 0U && (reinterpret_cast<std::uintptr_t>(a.w.data) & 7U) == 0U &&
        (a.w.row_bytes & 7U) == 0U && (reinterpret_cast<std::uintptr_t>(a.out) & 15U) == 0U) {
      const std::uint32_t segs = a.w.k / kSegment;
      const dim3 grid((segs + 255U) / 256U, min(a.rows, 65535U));
      DequantNvfp4PackedKernel<false><<<grid, 256, 0, s>>>(a);
    } else {
      DequantRowsKernel<__nv_bfloat16, Nvfp4Split><<<blocks, 256, 0, s>>>(a);
    }
  } else if (a.decoder == DecoderId::kNvfp4Atoms) {
    if (a.f16) return std::unexpected("dequant rows: NVFP4 scale atoms decodes to BF16 only");
    if ((a.w.k % kSegment) == 0U && (reinterpret_cast<std::uintptr_t>(a.w.data) & 7U) == 0U &&
        (a.w.row_bytes & 7U) == 0U && (reinterpret_cast<std::uintptr_t>(a.out) & 15U) == 0U) {
      const std::uint32_t segs = a.w.k / kSegment;
      const dim3 grid((segs + 255U) / 256U, min(a.rows, 65535U));
      DequantNvfp4PackedKernel<true><<<grid, 256, 0, s>>>(a);
    } else {
      DequantRowsKernel<__nv_bfloat16, Nvfp4Atoms><<<blocks, 256, 0, s>>>(a);
    }
  } else if (a.decoder == DecoderId::kAffineSplit && a.w.bits == 4U && a.w.group >= 32U &&
             std::has_single_bit(a.w.group) && (a.w.k % 32U) == 0U && a.w.tensor_scale == nullptr &&
             (reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U &&
             (a.w.row_bytes & 15U) == 0U && (reinterpret_cast<std::uintptr_t>(a.out) & 15U) == 0U) {
    const std::uint32_t chunks = a.w.k >> 5U;
    const std::uint32_t group_shift = static_cast<std::uint32_t>(std::countr_zero(a.w.group));
    const std::uint64_t zero_row =
        (((static_cast<std::uint64_t>(a.w.k / a.w.group) * 4U) + 7U) / 8U);
    const dim3 grid((chunks + 255U) / 256U, min(a.rows, 65535U));
    if (a.f16) {
      DequantAffine4RowsKernel<__half><<<grid, 256, 0, s>>>(a, group_shift, zero_row);
    } else {
      DequantAffine4RowsKernel<__nv_bfloat16><<<grid, 256, 0, s>>>(a, group_shift, zero_row);
    }
  } else if (a.f16) {
    DequantRowsKernel<__half, AffineSplit><<<blocks, 256, 0, s>>>(a);
  } else {
    DequantRowsKernel<__nv_bfloat16, AffineSplit><<<blocks, 256, 0, s>>>(a);
  }
  return Launched("llmp.decode.dequant_rows");
}

Status LaunchConvertInput(const ConvertInputArgs& a, Stream stream) {
  if (a.k == 0 || a.rows == 0) return {};
  auto* s = static_cast<cudaStream_t>(stream);
  if (a.order != nullptr) {
    const std::uint64_t smem_bytes = static_cast<std::uint64_t>(a.k) * sizeof(std::uint16_t);
    const std::uint32_t max_smem =
        a.f16 ? ConvertPermutedOptin<__half>() : ConvertPermutedOptin<__nv_bfloat16>();
    if (smem_bytes <= max_smem) {
      const unsigned grid_x = min(a.rows, 65535U);
      if (a.f16) {
        ConvertInputPermutedKernel<__half>
            <<<grid_x, 256, static_cast<std::size_t>(smem_bytes), s>>>(a);
      } else {
        ConvertInputPermutedKernel<__nv_bfloat16>
            <<<grid_x, 256, static_cast<std::size_t>(smem_bytes), s>>>(a);
      }
      return Launched("llmp.decode.convert_input");
    }
  }
  const bool vec4 = a.order == nullptr && (a.k & 3U) == 0U && (a.x_stride & 3U) == 0U &&
                    ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) == 0U) &&
                    ((reinterpret_cast<std::uintptr_t>(a.out) & 7U) == 0U);
  const std::uint32_t items = vec4 ? (a.k >> 2U) : a.k;
  const dim3 grid(min((items + 255U) / 256U, 64U), min(a.rows, 65535U));
  if (a.f16) {
    ConvertInputKernel<__half><<<grid, 256, 0, s>>>(a);
  } else {
    ConvertInputKernel<__nv_bfloat16><<<grid, 256, 0, s>>>(a);
  }
  return Launched("llmp.decode.convert_input");
}

Status LaunchPermuteBf16Input(const PermuteBf16InputArgs& a, Stream stream) {
  if (a.k == 0 || a.rows == 0) return {};
  if (a.order == nullptr) return std::unexpected("permute_bf16_input: null order");
  auto* s = static_cast<cudaStream_t>(stream);
  const std::uint64_t smem_bytes = static_cast<std::uint64_t>(a.k) * sizeof(std::uint16_t);
  const std::uint32_t max_smem = PermuteBf16Optin();
  if (smem_bytes <= max_smem) {
    const unsigned grid_x = min(a.rows, 65535U);
    PermuteBf16InputKernel<<<grid_x, 256, static_cast<std::size_t>(smem_bytes), s>>>(a);
  } else {
    const dim3 grid(min((a.k + 255U) / 256U, 64U), min(a.rows, 65535U));
    PermuteBf16InputDirectKernel<<<grid, 256, 0, s>>>(a);
  }
  return Launched("llmp.decode.permute_bf16_input");
}

Status LaunchGatherColumns(const GatherColumnsArgs& a, Stream stream) {
  if (a.k == 0 || a.rows == 0) return {};
  const dim3 grid(min((a.k + 255U) / 256U, 64U), min(a.rows, 65535U));
  GatherColumnsKernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.gather_columns");
}

Status LaunchGatherPairs(const GatherPairsArgs& a, Stream stream) {
  if (a.experts_count == 0 || a.pairs == 0) return {};
  const dim3 grid(min(a.pairs, 64U), a.experts_count);
  GatherPairsKernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.gather_pairs");
}

const DecoderKernels* AffineKernels(DecoderId id) {
  return id == DecoderId::kAffineSplit      ? &kAffine
         : id == DecoderId::kAffinePermuted ? &kAffinePermuted
                                            : nullptr;
}

namespace {

bool TryLaunchAffineMultiGroup(const MultiArgs& a, const AffineDevice& device, cudaStream_t s) {
  if (a.num_projs < 2U || a.num_projs > kMaxMultiProjs) return false;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if ((a.w[i].scale_type & (kAffineI8Inputs | kAffineFractionalOffset)) != 0U) return false;
  }
  const std::uint32_t groups = AffineGroupsPerChunk(a.w[0]);
  const bool offset = AffineOffset(a.w[0]);
  MultiArgs ma = a;
  const std::uint32_t* orders[kMaxMultiProjs] = {};
  std::uint32_t num_orders = 1U;
  bool orders_ok = true;
  if (ma.permuted) {
    num_orders = 0U;
    for (std::uint32_t i = 0U; i < ma.num_projs; ++i) {
      const std::uint32_t* const ord = ma.w[i].input_order;
      if (ord == nullptr) {
        orders_ok = false;
        num_orders = 0U;
        break;
      }
      if (reinterpret_cast<std::uintptr_t>(ord) % 16U != 0U) {
        orders_ok = false;
      }
      std::uint32_t found = num_orders;
      for (std::uint32_t u = 0U; u < num_orders; ++u) {
        if (orders[u] == ord) {
          found = u;
          break;
        }
      }
      if (found == num_orders) orders[num_orders++] = ord;
      ma.order_idx[i] = found;
    }
    ma.num_orders = num_orders;
  }
  const std::uint32_t* const order0 = ma.permuted ? orders[0] : nullptr;
  const bool shared_order = !ma.permuted || num_orders == 1U;
  const bool x_ok =
      ma.permuted ? orders_ok
                  : (reinterpret_cast<std::uintptr_t>(ma.x) % 16U == 0 && (ma.x_stride % 4U) == 0U);
  if (TryLaunchAffineBf16OffsetM1Multi(ma, s) || TryLaunchAffineZpMmaMulti(ma, device, s) ||
      TryLaunchAffineZpVec128Multi(ma, device, s) || TryLaunchAffineBf16OffsetMnMulti(ma, s) ||
      TryLaunchAffineQmmSmallMMulti(ma, device, s)) {
    return true;
  }
  if (device.clusters && groups != 0U && device.mma && ma.rows >= 1U && x_ok) {
    const bool f16_tiles = (ma.w[0].scale_type & kAffineF16Tiles) != 0U;
    for (std::uint32_t i = 1U; i < ma.num_projs; ++i) {
      if (AffineGroupsPerChunk(ma.w[i]) != groups || AffineOffset(ma.w[i]) != offset ||
          ma.w[i].k != ma.w[0].k || ((ma.w[i].scale_type & kAffineF16Tiles) != 0U) != f16_tiles) {
        return false;
      }
    }
    const bool use_bf16 = ma.bf16_input_truncation && offset &&
                          (ma.w[0].scale_type & (kAffineF16Tiles | kAffineFractionalOffset)) == 0U;
    if (use_bf16 && groups == 2U) {
      // Group=64 BF16 MLX: lightweight non-persistent DSMEM cluster multi
      // (never persistent Stream-K, which spills registers at kP == 2).
      return TryLaunchAffineClusterMulti<__nv_bfloat16, 2, true>(ma, device.sms, s, orders,
                                                                 num_orders);
    }
    if (use_bf16 && groups == 1U) {
      return TryLaunchAffineClusterMulti<__nv_bfloat16, 1, true>(ma, device.sms, s, orders,
                                                                 num_orders);
    }
    if (use_bf16 && groups == 4U) {
      return TryLaunchAffineClusterMulti<__nv_bfloat16, 4, true>(ma, device.sms, s, orders,
                                                                 num_orders);
    }
    if (offset && shared_order && groups != 2U) {
      return groups == 1U
                 ? TryLaunchAffinePersistentMulti<__half, 1, true>(ma, device.sms, s, order0)
                 : TryLaunchAffinePersistentMulti<__half, 4, true>(ma, device.sms, s, order0);
    }
    if (!offset && (ma.w[0].scale_type & kAffineF16Tiles) != 0 && groups == 1U) {
      return TryLaunchAffineClusterMulti<Half1, 1, false>(ma, device.sms, s, orders, num_orders);
    }
    if (!offset && groups == 1U) {
      std::uint64_t total_codes = 0U;
      for (std::uint32_t i = 0U; i < ma.num_projs; ++i)
        total_codes += (static_cast<std::uint64_t>(ma.outputs[i]) * ma.w[0].k) / 2U;
      if (total_codes >= (2ULL << 20U)) {
        return TryLaunchAffineClusterMulti<__nv_bfloat16, 1, false>(ma, device.sms, s, orders,
                                                                    num_orders);
      }
      if (shared_order) {
        return TryLaunchAffinePersistentMulti<__half, 1, false>(ma, device.sms, s, order0);
      }
    } else if (!offset && shared_order && groups == 4U) {
      return TryLaunchAffinePersistentMulti<__half, 4, false>(ma, device.sms, s, order0);
    }
  }
  return false;
}

Status LaunchSingleFromMulti(const MultiArgs& a, std::uint32_t i, Stream stream) {
  Args single;
  single.w = a.w[i];
  single.first = a.first[i];
  single.outputs = a.outputs[i];
  single.rows = a.rows;
  single.x = a.x;
  single.x_stride = a.x_stride;
  single.y = a.y[i];
  single.y_stride = a.y_stride[i];
  single.prepared = a.prepared;
  single.prepared_bytes = a.prepared_bytes;
  single.vector_path = VectorPath::kAutoRows;
  single.bf16_input_truncation = a.bf16_input_truncation;
  if (a.permuted) {
    single.order = a.w[i].input_order;
    single.gather_scratch = a.gather_scratch;
  }
  return LaunchAffineVector<false>(single, stream);
}

}  // namespace

Status LaunchAffineVectorMulti(const MultiArgs& a, Stream stream) {
  if (a.num_projs < 2U || a.num_projs > kMaxMultiProjs) {
    return std::unexpected("vector_multi: requires 2 to 4 projections");
  }
  if (TryLaunchFracQ4G256W4A8Multi(a, stream)) {
    return Launched("llmp.decode.frac_q4_w4a8_multi");
  }
  if (TryLaunchFracQ4G256W4A16F32Multi(a, stream)) {
    return Launched("llmp.decode.frac_q4_w4a16_multi");
  }
  const AffineDevice device = AffineDeviceOf();
  auto* const s = static_cast<cudaStream_t>(stream);
  if (TryLaunchAffineMultiGroup(a, device, s)) {
    return Launched("llmp.decode.vector_multi");
  }
  // When 1+ sibling projections differ in (groups, offset, k, f16_tiles, bits,
  // group), partition into matching subsets and launch each >=2 subset fused
  // instead of falling back to num_projs separate single launches.
  if (a.num_projs >= 3U) {
    bool handled[kMaxMultiProjs] = {};
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      if (handled[i]) continue;
      const std::uint32_t gi = AffineGroupsPerChunk(a.w[i]);
      const bool oi = AffineOffset(a.w[i]);
      const bool fi = (a.w[i].scale_type & kAffineF16Tiles) != 0U;
      MultiArgs sub = a;
      sub.num_projs = 0U;
      std::uint32_t members[kMaxMultiProjs] = {};
      for (std::uint32_t j = i; j < a.num_projs; ++j) {
        if (handled[j]) continue;
        if (AffineGroupsPerChunk(a.w[j]) == gi && AffineOffset(a.w[j]) == oi &&
            a.w[j].k == a.w[i].k && ((a.w[j].scale_type & kAffineF16Tiles) != 0U) == fi &&
            (a.w[j].scale_type & kAffineFractionalOffset) ==
                (a.w[i].scale_type & kAffineFractionalOffset) &&
            a.w[j].bits == a.w[i].bits && a.w[j].group == a.w[i].group) {
          const std::uint32_t slot = sub.num_projs++;
          sub.w[slot] = a.w[j];
          sub.first[slot] = a.first[j];
          sub.outputs[slot] = a.outputs[j];
          sub.y[slot] = a.y[j];
          sub.y_stride[slot] = a.y_stride[j];
          members[slot] = j;
          handled[j] = true;
        }
      }
      if (sub.num_projs >= 2U && TryLaunchAffineMultiGroup(sub, device, s)) {
        continue;
      }
      for (std::uint32_t m = 0U; m < sub.num_projs; ++m) {
        if (auto st = LaunchSingleFromMulti(a, members[m], stream); !st) return st;
      }
    }
    return Launched("llmp.decode.vector_multi");
  }
  // Fallback: run each projection via LaunchAffineVector.
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (auto st = LaunchSingleFromMulti(a, i, stream); !st) return st;
  }
  return Launched("llmp.decode.vector_multi");
}

bool FracQ4G256W4A8Fits(const Operand& w) {
  return w.bits == 4U && w.group == 256U && (w.scale_type & kAffineScaleElement) == 1U &&
         (w.scale_type & kAffineZeroPoint) == 0U && (w.scale_type & kAffineF16Tiles) == 0U &&
         (w.scale_type & kAffineFractionalOffset) != 0U && (w.scale_type & kAffineI8Inputs) != 0U &&
         w.data != nullptr && w.scales != nullptr && w.biases != nullptr &&
         w.input_order == nullptr && w.k >= 256U && (w.k % 256U) == 0U &&
         ((reinterpret_cast<std::uintptr_t>(w.data) | w.row_bytes) & 7U) == 0U &&
         ((reinterpret_cast<std::uintptr_t>(w.scales) | reinterpret_cast<std::uintptr_t>(w.biases) |
           w.scale_row_bytes) &
          1U) == 0U;
}
Status LaunchFracQ4G256W4A8(const Args& a, Stream stream) {
  return LaunchFracQ4G256W4A8Impl<false>(a, stream);
}
Status LaunchFracQ4G256W4A8Glu(const Args& a, Stream stream) {
  return LaunchFracQ4G256W4A8Impl<true>(a, stream);
}
bool AffineGroupedPipeFits(const Operand& w) {
  return (w.bits == 4 || w.bits == 5 || w.bits == 6 || w.bits == 8) &&
         (w.scale_type & kAffineZeroPoint) == 0 && (w.scale_type & kAffineF16Tiles) == 0 &&
         (w.scale_type & kAffineFractionalOffset) == 0 &&
         (w.group == 32U || (w.group >= kAfPipeBK && (w.group % kAfPipeBK) == 0U)) &&
         (w.k % kAfPipeBK) == 0;
}
bool AffineDensePipeFits(const Operand& w) {
  return w.bits == 4 && (w.scale_type & kAffineZeroPoint) == 0 &&
         (w.scale_type & kAffineF16Tiles) == 0 && (w.scale_type & kAffineI8Inputs) == 0 &&
         (w.group == 32U || (w.group >= kAfDenseBK && (w.group % kAfDenseBK) == 0U)) &&
         (w.k % kAfDenseBK) == 0;
}
bool AffineDensePipeBf16Fits(const Operand& w) {
  return w.bits == 4 && (w.scale_type & kAffineF16Tiles) == 0 &&
         (w.scale_type & kAffineI8Inputs) == 0 &&
         (w.group == 32U || (w.group >= kAfDenseBK && (w.group % kAfDenseBK) == 0U)) &&
         (w.k % kAfDenseBK) == 0;
}
bool AffineDensePipeF16ZpFits(const Operand& w) {
  return w.bits == 4U && (w.scale_type & kAffineZeroPoint) != 0U &&
         (w.scale_type & kAffineF16Tiles) != 0U && (w.scale_type & kAffineScaleElement) == 1U &&
         w.group >= kAfDenseBK && (w.group % kAfDenseBK) == 0U && std::has_single_bit(w.group) &&
         (w.k % kAfDenseBK) == 0U;
}
std::uint32_t AffineDeviceArch() {
  const int arch = AffineDeviceOf().arch;
  return arch > 0 ? static_cast<std::uint32_t>(arch) : 0U;
}
std::uint32_t AffineDeviceSms() {
  const int sms = AffineDeviceOf().sms;
  return sms > 0 ? static_cast<std::uint32_t>(sms) : 0U;
}
bool AffineDeviceHas(std::uint32_t needs) {
  return (execution::FeaturesForArch(AffineDeviceArch()) & needs) == needs;
}
bool AffineDeviceIntegratedProfile() {
  static std::atomic<int> cache[16] = {};  // 0 unread, 1 no, 2 yes
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  if (device < 16) {
    const int cached = cache[device].load(std::memory_order_relaxed);
    if (cached != 0) return cached == 2;
  }
  const std::uint32_t arch = AffineDeviceArch();
  int integrated = 0;
  if (arch == 0U) return false;
  if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const bool profile = execution::IntegratedBlockScaledProfile(arch, integrated != 0);
  if (device < 16) cache[device].store(profile ? 2 : 1, std::memory_order_relaxed);
  return profile;
}

Status LaunchAffineDensePipeF16Zp(const Args& a, Stream stream) {
  if (!AffineDensePipeF16ZpFits(a.w)) {
    return std::unexpected(
        "dense pipe f16 zp: requires 4-bit zero-point F16-scale affine with K multiple of 64");
  }
  if (a.rows == 0 || a.outputs == 0) return {};
  if (a.x_bf16 == nullptr || (reinterpret_cast<std::uintptr_t>(a.x_bf16) & 15U) != 0U ||
      (a.x_stride % 8U) != 0U) {
    return std::unexpected("dense pipe f16 zp: requires 16-byte aligned F16 input with stride % 8");
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint32_t group_shift = static_cast<std::uint32_t>(std::countr_zero(a.w.group));
  const std::uint64_t zero_row = (((static_cast<std::uint64_t>(a.w.k / a.w.group) * 4U) + 7U) / 8U);
  // 256x128x64 (1 CTA/SM) beats 128x128x64 (2 CTAs/SM) at long K (>= 8192, e.g.
  // Llama-70B K=8192/28672: +4.5–10%), whereas 128x128x64 (2 CTAs/SM) beats
  // 256x128x64 at shorter K (< 8192, e.g. Qwen3.8 MLX K=2560/6144: +3.7–13.6%)
  // by overlapping prologue/epilogue and barrier stalls across 2 CTAs/SM.
  const bool wide_m =
      (a.rows >= 512U) && (a.w.k >= 8192U) &&
      (static_cast<std::uint64_t>(Blocks(a.rows, kAfDenseBMWide)) * Blocks(a.outputs, kAfDenseBN) >=
       2ULL * AffineMinWideCtas(AffineDeviceOf()));
  if (wide_m &&
      LaunchAffineDensePipeF16ZpInst<kAfDenseBMWide, kAfDenseBN, 2>(a, group_shift, zero_row, s)) {
    return Launched("llmp.decode.affine_dense_pipe_f16_zp");
  }
  if (LaunchAffineDensePipeF16ZpInst<kAfDenseBM, kAfDenseBN, 2>(a, group_shift, zero_row, s)) {
    return Launched("llmp.decode.affine_dense_pipe_f16_zp");
  }
  return std::unexpected("dense pipe f16 zp: device lacks required shared memory");
}

Status LaunchAffineDensePipeF16ZpGlu(const Args& a, Stream stream) {
  if (!AffineDensePipeF16ZpFits(a.w) || !AffineDensePipeF16ZpFits(a.w2) ||
      a.w2.group != a.w.group || a.w2.k != a.w.k) {
    return std::unexpected(
        "dense pipe f16 zp glu: requires matching 4-bit zero-point F16-scale affine weights");
  }
  if (a.rows == 0 || a.outputs == 0) return {};
  if (a.x_bf16 == nullptr || (reinterpret_cast<std::uintptr_t>(a.x_bf16) & 15U) != 0U ||
      (a.x_stride % 8U) != 0U) {
    return std::unexpected(
        "dense pipe f16 zp glu: requires 16-byte aligned F16 input with stride % 8");
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint32_t group_shift = static_cast<std::uint32_t>(std::countr_zero(a.w.group));
  const std::uint64_t zero_row = (((static_cast<std::uint64_t>(a.w.k / a.w.group) * 4U) + 7U) / 8U);
  if (a.x2 != nullptr) {
    if ((reinterpret_cast<std::uintptr_t>(a.x2) & 15U) != 0U) {
      return std::unexpected("dense pipe f16 zp glu: requires 16-byte aligned second F16 input");
    }
    if (LaunchAffineDensePipeF16ZpInst<64, kAfDenseBN, 2, true, true>(a, group_shift, zero_row,
                                                                      s)) {
      return Launched("llmp.decode.affine_dense_pipe_f16_zp_glu");
    }
    return std::unexpected("dense pipe f16 zp glu: device lacks required shared memory");
  }
  const bool wide_m = (a.rows >= 512U) && (a.w.k >= 8192U) &&
                      (static_cast<std::uint64_t>(Blocks(a.rows, kAfDenseBMWide)) *
                           Blocks(a.outputs, kAfDenseBN / 2) >=
                       AffineMinWideCtas(AffineDeviceOf()));
  if (wide_m && LaunchAffineDensePipeF16ZpInst<kAfDenseBMWide, kAfDenseBN, 2, true>(a, group_shift,
                                                                                    zero_row, s)) {
    return Launched("llmp.decode.affine_dense_pipe_f16_zp_glu");
  }
  if (LaunchAffineDensePipeF16ZpInst<kAfDenseBM, kAfDenseBN, 2, true>(a, group_shift, zero_row,
                                                                      s)) {
    return Launched("llmp.decode.affine_dense_pipe_f16_zp_glu");
  }
  return std::unexpected("dense pipe f16 zp glu: device lacks required shared memory");
}

Status LaunchAffineDensePipe(const Args& a, Stream stream) {
  if (!AffineDensePipeBf16Fits(a.w)) {
    return std::unexpected("dense pipe: requires 4-bit BF16 affine with K a multiple of 64");
  }
  if (a.rows == 0 || a.outputs == 0) return {};
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool frac_off = (a.w.scale_type & kAffineFractionalOffset) != 0U;
  const bool bf16_scale = !frac_off && (a.w.scale_type & kAffineScaleElement) == 2U;
  const bool bf16_out = a.y_bf16 != nullptr;
  const bool zp = (a.w.scale_type & kAffineZeroPoint) != 0U;
  if (!zp && bf16_in && bf16_scale && a.rows <= 4U && (a.w.group == 32U || a.w.group == 64U) &&
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a.x_bf16) & 15U) == 0U) && ((a.x_stride & 7U) == 0U)) {
    const bool grp32 = (a.w.group == 32U);
    if (bf16_out) {
      return grp32 ? LaunchAffineBf16IoVec<true, true>(a, s)
                   : LaunchAffineBf16IoVec<false, true>(a, s);
    }
    return grp32 ? LaunchAffineBf16IoVec<true, false>(a, s)
                 : LaunchAffineBf16IoVec<false, false>(a, s);
  }
  // 256x128x64 (1 CTA/SM) beats 128x128x64 (2 CTAs/SM) at long K (>= 8192, e.g.
  // Llama-70B K=8192/28672: +4.5–10%), whereas 128x128x64 (2 CTAs/SM) beats
  // 256x128x64 at shorter K (< 8192, e.g. Qwen3.8 MLX K=2560/6144: +3.7–13.6%)
  // by overlapping prologue/epilogue and barrier stalls across 2 CTAs/SM.
  const bool wide_m =
      (a.rows >= 512U) && (a.w.k >= 8192U) &&
      (static_cast<std::uint64_t>(Blocks(a.rows, kAfDenseBMWide)) * Blocks(a.outputs, kAfDenseBN) >=
       2ULL * AffineMinWideCtas(AffineDeviceOf()));
  if (zp) {
    if (bf16_out) {
      if (bf16_in) {
        return bf16_scale ? LaunchAffineDensePipeKind<true, true, true, false, true>(a, wide_m, s)
                          : LaunchAffineDensePipeKind<true, false, true, false, true>(a, wide_m, s);
      }
      return std::unexpected("dense pipe zp: F32 input with BF16 output requires BF16 input");
    }
    if (bf16_in) {
      return bf16_scale ? LaunchAffineDensePipeKind<true, true, false, false, true>(a, wide_m, s)
                        : LaunchAffineDensePipeKind<true, false, false, false, true>(a, wide_m, s);
    }
    return bf16_scale ? LaunchAffineDensePipeKind<false, true, false, false, true>(a, wide_m, s)
                      : LaunchAffineDensePipeKind<false, false, false, false, true>(a, wide_m, s);
  }
  if (bf16_out) {
    if (bf16_in) {
      return bf16_scale ? LaunchAffineDensePipeKind<true, true, true>(a, wide_m, s)
                        : LaunchAffineDensePipeKind<true, false, true>(a, wide_m, s);
    }
    return bf16_scale ? LaunchAffineDensePipeKind<false, true, true>(a, wide_m, s)
                      : LaunchAffineDensePipeKind<false, false, true>(a, wide_m, s);
  }
  if (bf16_in) {
    return bf16_scale ? LaunchAffineDensePipeKind<true, true, false>(a, wide_m, s)
                      : LaunchAffineDensePipeKind<true, false, false>(a, wide_m, s);
  }
  return bf16_scale ? LaunchAffineDensePipeKind<false, true, false>(a, wide_m, s)
                    : LaunchAffineDensePipeKind<false, false, false>(a, wide_m, s);
}

Status LaunchAffineDensePipeGlu(const Args& a, Stream stream) {
  if (!AffineDensePipeFits(a.w) || !AffineDensePipeFits(a.w2) || a.w2.group != a.w.group ||
      a.w2.k != a.w.k ||
      (a.w.scale_type & kAffineScaleElement) != (a.w2.scale_type & kAffineScaleElement)) {
    return std::unexpected("dense pipe glu: requires matching 4-bit bias-mode BF16 affine weights");
  }
  if (a.rows == 0 || a.outputs == 0) return {};
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool frac_off = ((a.w.scale_type | a.w2.scale_type) & kAffineFractionalOffset) != 0U;
  const bool bf16_scale = !frac_off && (a.w.scale_type & kAffineScaleElement) == 2U;
  const bool bf16_out = a.y_bf16 != nullptr;
  const bool wide_m = (a.rows >= 512U) && (a.w.k >= 8192U) &&
                      (static_cast<std::uint64_t>(Blocks(a.rows, kAfDenseBMWide)) *
                           Blocks(a.outputs, kAfDenseBN / 2) >=
                       AffineMinWideCtas(AffineDeviceOf()));
  if (bf16_out) {
    if (bf16_in) {
      return bf16_scale ? LaunchAffineDensePipeKind<true, true, true, true>(a, wide_m, s)
                        : LaunchAffineDensePipeKind<true, false, true, true>(a, wide_m, s);
    }
    return bf16_scale ? LaunchAffineDensePipeKind<false, true, true, true>(a, wide_m, s)
                      : LaunchAffineDensePipeKind<false, false, true, true>(a, wide_m, s);
  }
  if (bf16_in) {
    return bf16_scale ? LaunchAffineDensePipeKind<true, true, false, true>(a, wide_m, s)
                      : LaunchAffineDensePipeKind<true, false, false, true>(a, wide_m, s);
  }
  return bf16_scale ? LaunchAffineDensePipeKind<false, true, false, true>(a, wide_m, s)
                    : LaunchAffineDensePipeKind<false, false, false, true>(a, wide_m, s);
}

Status LaunchAffineDensePipeHcMix(const Args& a, Stream stream) {
  if (!AffineDensePipeFits(a.w) || (a.w.scale_type & kAffineScaleElement) != 2U ||
      (a.w.scale_type & kAffineFractionalOffset) != 0U) {
    return std::unexpected("dense pipe hc_mix: requires 4-bit bias-mode BF16-scale affine weight");
  }
  if (a.rows == 0 || a.outputs == 0) return {};
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool bf16_out = a.y_bf16 != nullptr;
  const bool ok = bf16_out ? LaunchAffineDensePipeHcMixInst<kAfDenseBM, kAfDenseBN, 2, true>(a, s)
                           : LaunchAffineDensePipeHcMixInst<kAfDenseBM, kAfDenseBN, 2, false>(a, s);
  if (!ok) return std::unexpected("dense pipe hc_mix: device lacks required shared memory");
  return Launched("llmp.decode.affine_dense_pipe_hc_mix");
}

Status LaunchAffineGroupedVector(const Args& a, bool glu, Stream stream) {
  if (!AffineGroupedVectorFits(a.w) || a.outputs == 0U || a.experts == nullptr ||
      a.experts_count == 0U) {
    return std::unexpected("grouped vector: unsupported affine weight or empty geometry");
  }
  if (glu && (a.glu != 0U || !AffineGroupedVectorFits(a.w2) || a.w2.bits != a.w.bits ||
              a.experts2 == nullptr || a.w2.k != a.w.k)) {
    return std::unexpected("grouped vector glu: unsupported up weight");
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool ok =
      glu ? LaunchAffineGroupedVector<true>(a, s) : LaunchAffineGroupedVector<false>(a, s);
  if (!ok) return std::unexpected("grouped vector: launch failed");
  return Launched(glu ? "llmp.decode.grouped_glu" : "llmp.decode.grouped");
}

}  // namespace llmp::kernels::decode
