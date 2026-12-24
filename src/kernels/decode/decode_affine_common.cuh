// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Shared constants, device helpers, device capability cache, launch wrapper,
// and cross-TU host launcher declarations for the split decode_affine*.cu units.
#pragma once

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

// Declared here so LaunchAffineMatrix (decode_affine.cu) can call it.
bool AffineDensePipeBf16Fits(const Operand& w);

namespace affine_common {

namespace cg = cooperative_groups;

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

// The current device's SMs, capabilities, L2 and per-SM shared memory budgets.
struct AffineDevice {
  int sms = 0;
  int arch = 0;  // major * 10 + minor
  bool mma = false;
  bool clusters = false;
  std::uint64_t l2_bytes = 0;
  std::uint64_t smem_per_sm = 0;
};
inline AffineDevice AffineDeviceOf() {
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
inline std::uint32_t AffineGroupsPerChunk(const Operand& p) {
  if (p.bits != 4 || p.group == 0 || p.group % 32U != 0 || p.k % p.group != 0 ||
      p.k % kAffineChunk != 0)
    return 0;
  if (reinterpret_cast<std::uintptr_t>(p.data) % 16U != 0 || p.row_bytes % 16U != 0) return 0;
  return p.group % 128U == 0 ? 1U : p.group == 64U ? 2U : p.group == 32U ? 4U : 0U;
}

// At most two resident blocks an SM (the staged input takes the rest of its
// shared memory).
inline constexpr int kAffineResidentBlocks = 2;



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


// Inputs the kernel splits: a GLU's up may read its own.
inline std::uint32_t AffineInputs(const Args& a) {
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

inline bool AffineOffset(const Operand& p) {
  return (p.scale_type & kAffineZeroPoint) == 0 && (p.scale_type & kAffineI8Inputs) == 0 &&
         p.biases != nullptr;
}

template <bool kGlu>
std::uint64_t AffineCodes(const Args& a) {
  return static_cast<std::uint64_t>(a.outputs) * a.w.k / 2U * (kGlu ? 2U : 1U);
}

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

inline bool AffineBf16OffsetM1WeightFits4(const Operand& w) {
  return w.bits == 4U && (w.group == 64U || w.group == 32U) &&
         (w.scale_type & kAffineF16Tiles) == 0U && (w.scale_type & kAffineZeroPoint) == 0U &&
         (w.scale_type & kAffineFractionalOffset) == 0U &&
         (w.scale_type & kAffineScaleElement) == 2U && w.biases != nullptr && w.k >= 64U &&
         (w.k % 64U) == 0U && (reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U &&
         (w.row_bytes & 15U) == 0U;
}

inline bool AffineBf16OffsetM1WeightFits(const Operand& w) {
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

inline bool AffineBf16OffsetM1G64Aligned(const Operand& w) {
  const std::uintptr_t align_mask = (w.bits == 4U) ? 31U : (w.bits == 5U) ? 7U : 15U;
  return w.group == 64U && (reinterpret_cast<std::uintptr_t>(w.data) & align_mask) == 0U &&
         (w.row_bytes & align_mask) == 0U;
}

inline bool AffineBf16OffsetM1G32Aligned(const Operand& w) {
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

__device__ __forceinline__ float AffineSum8Bf16(uint4 v) {
  const float s0 = __uint_as_float(v.x << 16U) + __uint_as_float(v.x & ~0xFFFFU);
  const float s1 = __uint_as_float(v.y << 16U) + __uint_as_float(v.y & ~0xFFFFU);
  const float s2 = __uint_as_float(v.z << 16U) + __uint_as_float(v.z & ~0xFFFFU);
  const float s3 = __uint_as_float(v.w << 16U) + __uint_as_float(v.w & ~0xFFFFU);
  return (s0 + s1) + (s2 + s3);
}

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


__device__ __forceinline__ void RedAddF32(float* dst, float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" : : "l"(dst), "f"(val) : "memory");
#else
  atomicAdd(dst, val);
#endif
}


inline constexpr int kAfDenseBM = 128;
inline constexpr int kAfDenseBMWide = 256;
inline constexpr int kAfDenseBN = 128;
inline constexpr int kAfDenseBK = 64;
inline constexpr int kAfDenseThreads = 256;
inline constexpr int kAfDenseCodeStride = 32;

inline bool AffineGroupedVectorFits(const Operand& w) {
  return (w.bits == 4U || w.bits == 5U || w.bits == 6U || w.bits == 8U) &&
         (w.scale_type & kAffineZeroPoint) == 0 && (w.scale_type & kAffineF16Tiles) == 0 &&
         (w.scale_type & kAffineFractionalOffset) == 0 &&
         (w.group == 32U || (w.group >= 64U && (w.group % 64U) == 0U)) &&
         (w.k >= 64U && (w.k % 64U) == 0U) && (w.k % w.group) == 0U;
}

}  // namespace affine_common

// Cross-TU internal host launchers (never using-directive'd, so zero lookup
// ambiguity with anonymous-namespace implementations; no __global__ kernels
// cross TU boundaries).
namespace affine_dispatch {

// decode_affine_bf16.cu:
bool TryLaunchAffineBf16OffsetM1(const Args& a, bool glu, Stream stream);
bool TryLaunchAffineBf16OffsetM1Multi(const MultiArgs& a, cudaStream_t s);
bool TryLaunchAffineBf16OffsetMn(const Args& a, bool glu, Stream stream);
bool TryLaunchAffineBf16OffsetMnMulti(const MultiArgs& a, cudaStream_t s);

// decode_affine_zp_frac.cu:
bool TryLaunchAffineZpVec128(const Args& a, bool glu, Stream stream);
bool TryLaunchAffineZpVec128Multi(const MultiArgs& a,
                                  const affine_common::AffineDevice& device, cudaStream_t s);
bool TryLaunchAffineZpMmaSmallM(const Args& a, bool glu, Stream stream);
bool TryLaunchAffineZpMmaMulti(const MultiArgs& a,
                               const affine_common::AffineDevice& device, cudaStream_t s);
bool FracQ4G256W4A16F32Fits(const Operand& w);
Status LaunchFracQ4G256W4A16F32(const Args& a, bool glu, Stream stream);
bool TryLaunchFracQ4G256W4A16F32Multi(const MultiArgs& a, Stream stream);
Status LaunchFracQ4G256W4A8Impl(const Args& a, bool glu, Stream stream);
bool TryLaunchFracQ4G256W4A8Multi(const MultiArgs& a, Stream stream);

// decode_affine_pipe.cu:
Status LaunchAffineBf16IoVec(const Args& a, bool grp32, bool bf16_out, cudaStream_t s);
bool TryLaunchAffineQmmSmallM(const Args& a, bool glu, Stream stream);
bool TryLaunchAffineQmmSmallMMulti(const MultiArgs& a,
                                   const affine_common::AffineDevice& device, cudaStream_t s);

// decode_affine_grouped.cu:
bool TryLaunchAffineBiasVector(const Args& a, bool glu, Stream stream);
Status LaunchAffineGrouped(const Args& a, Stream stream);
Status LaunchAffineGroupedGlu(const Args& a, Stream stream);
Status LaunchAffineGroupedCombine(const Args& a, Stream stream);

}  // namespace affine_dispatch
}  // namespace llmp::kernels::decode
