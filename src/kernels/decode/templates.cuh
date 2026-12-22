// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The product templates over the block decoders (D-108): each takes a
// decoder (decoders.cuh) per weight and reads every weight byte it needs
// once per tile at its compressed size; what a decoder expands stays in
// registers or shared memory. Nothing is allocated, and no workspace is
// read or written beyond the operands.
//
//   Vector     y[t, j] = s(j) Σ_k W[first + j, k] x[t, k], t < rows <= 16:
//              a warp per output row, 8 warps a block; lane l decodes
//              segments l, l + 32, ... of the row into registers and
//              accumulates each input row in F32 (fmaf, in k order within
//              the lane), then a warp sum. One instantiation per row
//              bucket (1, 2, 4, 8, 16); a row's arithmetic is the same in
//              every bucket, so the product is row-invariant. Where a
//              decoder's screen measured it (VectorOutsOf), two or four
//              output rows a warp share each input load, same arithmetic.
//   VectorGlu  the same over a gate and an up weight, each its own
//              decoder, then out = glu(s_g g, s_u u) (ir::GluKind).
//   Matrix     tiles of 64 outputs by 16 or 64 input rows, 32 values of k
//              a step: the input rows converted to the decoder's Mma
//              element (BF16 or F16) and the weight tile decoded into
//              shared memory, then mma.sync m16n8k16 with F32
//              accumulation (sm_80 on); every output in the same k order
//              whatever its tile, so it is row-invariant too.
//   MatrixFma  the same tiles in F32 shared memory, F32 FMA: devices
//              without mma.sync, and exact-input checks.
//   Grouped    Matrix's tiles (MatrixFma for F32-only decoders) over an
//              expert's rows: a block per 64
//              outputs and expert, its pairs [offsets[e], offsets[e + 1])
//              of a worklist sorted by expert gathered from x and
//              scattered to y, 16 or 64 a tile; each expert's operand from
//              a device array (any base address per expert; one whose K or
//              N is not the product's is skipped).
//   Rows       rows gathered by index and decoded to F32, times the
//              tensor scale (the reference's rounding: bit-exact).
//
// s(j) is the weight's tensor scale of row first + j (1 without one),
// applied once to the sum.

#ifndef LLMP_KERNELS_DECODE_TEMPLATES_CUH_
#define LLMP_KERNELS_DECODE_TEMPLATES_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/operand.h"
#include "kernels/device/device_features.cuh"

namespace llmp::kernels::decode {

inline constexpr int kVectorWarps = 8;
inline constexpr int kTileN = 64;
inline constexpr int kTileK = 32;
inline constexpr int kTileThreads = 128;
inline constexpr std::uint64_t kColdWeightBytes = 4ULL << 20;
inline constexpr int kCoopXTileK = 1024;
inline constexpr int kCoopXTileSegs = kCoopXTileK / kSegment;                     // 64
inline constexpr int kCoopXTileVec4 = kCoopXTileK / 4;                            // 256
inline constexpr std::uint64_t kCoopXBytes = 4ULL * kCoopXTileK * sizeof(float);  // 16 KiB

// XOR swizzle for 128-bit shared-memory float4 loads/stores: maps each
// 8-lane quarter-warp of strided segment reads (f4 = 128*pass + 32*g + 4*i + q)
// and consecutive cooperative stores (f4 = base + 0..7) onto all 8 bank-groups
// with zero bank conflicts. Self-inverse bijection on [0, 256).
__device__ __forceinline__ std::uint32_t SwizzleX4(std::uint32_t f4) {
  return f4 ^ ((f4 >> 3U) & 3U);
}

#if defined(LLMP_PRECISION_E2M1_CVT)
// Hardware FP8->F16 for valid UE4M3 scales (bit 7 == 0), falling back to
// software Ue4m3 for bit 7 == 1 (NaN). Bit-identical to __float2half2_rn(Ue4m3(sb)).
__device__ __forceinline__ __half2 Ue4m3Half2(std::uint32_t sb) {
  if ((sb & 0x80U) == 0U) {
    const __half_raw sh = __nv_cvt_fp8_to_halfraw(static_cast<unsigned char>(sb), __NV_E4M3);
    return __half2(__half2_raw{sh.x, sh.x});
  }
  return __float2half2_rn(Ue4m3(sb));
}
#endif

__device__ __forceinline__ void DecodePdlSync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  asm volatile("" : : : "memory");
}

__device__ __forceinline__ void DecodePdlLc() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ float RowScale(const Operand& p, std::uint32_t row) {
  if (p.tensor_scale == nullptr) return 1.0f;
  return p.rows_per_scale > 0U ? __ldg(p.tensor_scale + (row / p.rows_per_scale))
                               : __ldg(p.tensor_scale);
}

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
  }
  return v;
}

__device__ __forceinline__ float Silu(float g) {
  if (g < -80.0f) {
    if (g < -709.0f) return -0.0f;
    const double gd = static_cast<double>(g);
    return static_cast<float>(gd * exp(gd));
  }
  return g / (1.0f + expf(-g));
}

// ir::GluKind: kSwiGlu 0, kGeGluErf 1, kGeGluTanh 2, kSwiGluClamp 3, kSwiGluSoftcap 5.
__device__ __forceinline__ float Glu(std::uint8_t kind, float g, float u, float limit,
                                     float up_limit = 0.0f) {
  switch (kind) {
    case 1:
      return 0.5f * g * (1.0f + erff(g * 0.70710678118654752f)) * u;
    case 2:
      return 0.5f * g * (1.0f + tanhf(0.79788456080286536f * (g + (0.044715f * g * g * g)))) * u;
    case 3: {
      const float gc = fminf(g, limit);
      const float uc = fminf(fmaxf(u, -limit), limit);
      return Silu(gc) * uc;
    }
    case 5: {
      const float sig = 1.0f / (1.0f + expf(-g));
      const float gc = limit * tanhf(g * (1.0f / limit));
      const float uc = up_limit * tanhf(u * (1.0f / up_limit));
      return (gc * sig) * uc;
    }
    default:
      return Silu(g) * u;
  }
}

// Whether a decoder's stored column i holds input order[i] (its operand's
// input_order), rather than input i: AffinePermuted's. Only the row gather
// reads it (to place each value at its column); permuted products gather
// their input by the order first (products.cc) and run AffineSplit.
template <class D, class = void>
struct PermutedInput : std::false_type {};
template <class D>
struct PermutedInput<D, std::void_t<decltype(D::kPermutedInput)>>
    : std::bool_constant<D::kPermutedInput> {};

// Whether D::Load already multiplies each decoded weight by RowScale(p, row)
// before accumulation (NVFP4 decoders, preventing pre-RowScale overflow when
// block_scale * x exceeds F32 range while (w * block_scale) * tensor_scale * x
// stays finite). Templates skip the epilogue RowScale when true.
template <class D, class = void>
struct PreScaledRowScale : std::false_type {};
template <class D>
struct PreScaledRowScale<D, std::void_t<decltype(D::kPreScaledRowScale)>>
    : std::bool_constant<D::kPreScaledRowScale> {};

// x[t, 16 seg .. 16 seg + 16) times the decoded segment, into each row's
// sum, for the rows the product has (x: a.x, or a GLU's up input a.x2).
// Coherent loads (no __ldg) so PDL kernels never hoist producer-written reads
// ahead of cudaGridDependencySynchronize() (RE-069).
template <int Cols>
__device__ __forceinline__ void Accumulate(const Args& a, std::uint32_t seg, const Values& w,
                                           float (&acc)[Cols], const float* x) {
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) < a.rows) {
      const auto* xp = reinterpret_cast<const float4*>(
          x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
      float s = acc[t];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xv = xp[q];
        s = fmaf(w[4 * q], xv.x, s);
        s = fmaf(w[(4 * q) + 1], xv.y, s);
        s = fmaf(w[(4 * q) + 2], xv.z, s);
        s = fmaf(w[(4 * q) + 3], xv.w, s);
      }
      acc[t] = s;
    }
  }
}

// Scheduling is independent of the shared load/FMA/reduction implementation.
struct OrdinaryVectorSchedule {
  static constexpr bool kProgrammatic = false;
  __device__ static void Before(const Args&, std::uint32_t, std::uint32_t) {}
  __device__ static void After() {}
};

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(__MUSACC__)
struct Q8_0PdlWideBlocks {
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const std::uint8_t* block =
        p.data + (row * p.row_bytes) + (static_cast<std::uint64_t>(seg / 2U) * kQ8_0BlockBytes);
    const auto* half = reinterpret_cast<const unsigned short*>(block);
    const float d = __half2float(__ushort_as_half(__ldg(half)));
    const std::uint8_t* q = block + 2 + ((seg & 1U) * 16U);
    const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(q);
    const auto* aligned = reinterpret_cast<const std::uint32_t*>(address & ~std::uintptr_t{3});
    const unsigned shift = static_cast<unsigned>((address & 2U) * 8U);
    // floor(q/4)*4 is either q or q-2; q-2 remains inside this block.
    // Four aligned words plus q[14..15] cover exactly the requested segment.
    const std::uint32_t words[5] = {__ldg(aligned), __ldg(aligned + 1), __ldg(aligned + 2),
                                    __ldg(aligned + 3),
                                    __ldg(reinterpret_cast<const unsigned short*>(q + 14))};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t packed = __funnelshift_r(words[i], words[i + 1], shift);
      v[4 * i] = d * static_cast<float>(static_cast<std::int8_t>(packed & 0xFFU));
      v[(4 * i) + 1] = d * static_cast<float>(static_cast<std::int8_t>((packed >> 8U) & 0xFFU));
      v[(4 * i) + 2] = d * static_cast<float>(static_cast<std::int8_t>((packed >> 16U) & 0xFFU));
      v[(4 * i) + 3] = d * static_cast<float>(static_cast<std::int8_t>(packed >> 24U));
    }
  }
};

struct Q8VectorPdlSchedule {
  static constexpr bool kProgrammatic = true;
  __device__ static void Before(const Args& a, std::uint32_t row, std::uint32_t lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Prefetch addresses only; operand values must remain behind the wait.
    if (lane < a.w.k / kSegment) {
      const auto* first = a.w.data + row * a.w.row_bytes +
                          static_cast<std::uint64_t>(lane / 2U) * kQ8_0BlockBytes + 2U +
                          (lane & 1U) * kSegment;
      asm volatile("prefetch.global.L2 [%0];" : : "l"(first));
    }
    cudaGridDependencySynchronize();
#endif
    asm volatile("" : : : "memory");
  }
  __device__ static void After() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
  }
};
#endif

// CTA-staged scale atoms (F7f). In CUTLASS's atoms (AtomOffset) a 32-byte
// sector holds the scales of four blocks of rows r and r + 1 (r even) and
// of their +32, +64 and +96 rows; one warp reading its row's 32 consecutive
// blocks touches eight atoms, a sector each for 4 useful bytes. Staged, a
// block's warps take rows that share sectors: Span consecutive base rows
// (r0 a multiple of Span) times the four 32-row groups of one 128-row
// atom, 4 · Span rows. The block loads its whole K of those rows' scales,
// Span 16-byte lines an atom (every byte used), into shared memory as
// [slot][block] bytes (slot = base offset + Span · group), then
// StagedAtomsKernel sums from there. The launch takes it only for products
// whose rows are whole atoms (first and outputs multiples of 128) and whose
// staged bytes fit (StagedAtomsFit).
inline constexpr std::uint32_t kStagedRows = 128;
__device__ __forceinline__ std::uint8_t* StagedScales() {
  extern __shared__ __align__(16) std::uint8_t staged_scales[];
  return staged_scales;
}
// Output row (from the product's first) of slot `slot` of block `block`.
template <int Span>
__device__ __forceinline__ std::uint32_t StagedOutput(std::uint32_t block, std::uint32_t slot) {
  constexpr std::uint32_t kBlocksPerAtom = 32U / Span;
  return ((block / kBlocksPerAtom) * kStagedRows) + ((block % kBlocksPerAtom) * Span) +
         (slot % Span) + (32U * (slot / Span));
}
// Traits for the block-scaled scale-atom decoders (Nvfp4Atoms, Mxfp8Atoms)
// that share CUTLASS's 128 x 4 (512-byte) scale atoms.
template <class D>
struct StagedAtomsTraits;

template <>
struct StagedAtomsTraits<Nvfp4Atoms> {
  static constexpr std::uint32_t kScaleBlock = kNvfp4Block;
  static constexpr std::uint32_t kSegBytes = 8U;
  using CodeWord = uint2;
  __device__ __forceinline__ static CodeWord ZeroCode() { return make_uint2(0U, 0U); }
  __device__ __forceinline__ static float Scale(std::uint32_t b) { return Ue4m3(b); }
  __device__ __forceinline__ static std::uint32_t ScaleIndex(std::uint32_t seg) { return seg; }
};

template <>
struct StagedAtomsTraits<Mxfp8Atoms> {
  static constexpr std::uint32_t kScaleBlock = kMxfp8Block;
  static constexpr std::uint32_t kSegBytes = 16U;
  using CodeWord = uint4;
  __device__ __forceinline__ static CodeWord ZeroCode() { return make_uint4(0U, 0U, 0U, 0U); }
  __device__ __forceinline__ static float Scale(std::uint32_t b) { return E8m0(b); }
  __device__ __forceinline__ static std::uint32_t ScaleIndex(std::uint32_t seg) { return seg / 2U; }
};

// Stages block `block`'s rows of `p` (rows from `first`, a multiple of 128).
template <class D, int Span>
__device__ __forceinline__ void StageAtoms(const Operand& p, std::uint32_t first,
                                           std::uint32_t block, std::uint8_t* to, bool cold) {
  constexpr std::uint32_t kScaleBlock = StagedAtomsTraits<D>::kScaleBlock;
  const auto atoms = static_cast<std::uint32_t>(p.k / (kScaleBlock * kAtomBlocks));
  const std::uint32_t base = first + StagedOutput<Span>(block, 0);
  const std::uint8_t* from = p.scales +
                             (static_cast<std::uint64_t>(base / kStagedRows) * atoms * kAtomBytes) +
                             ((base % 32U) * 16U);
  auto* words = reinterpret_cast<std::uint32_t*>(to);
  // kBatch lines a thread in flight before any is stored.
  constexpr int kBatch = 4;
  const std::uint32_t lines = atoms * Span;
  for (std::uint32_t first_line = threadIdx.x; first_line < lines;
       first_line += blockDim.x * kBatch) {
    uint4 line[kBatch];
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      const std::uint32_t i = first_line + (static_cast<std::uint32_t>(u) * blockDim.x);
      if (i < lines) {
        const std::uint8_t* src =
            from + (static_cast<std::uint64_t>(i / Span) * kAtomBytes) + ((i % Span) * 16U);
        line[u] = cold ? LoadStream128(src) : __ldg(reinterpret_cast<const uint4*>(src));
      }
    }
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      const std::uint32_t i = first_line + (static_cast<std::uint32_t>(u) * blockDim.x);
      if (i < lines) {
        const std::uint32_t atom = i / Span;
        const std::uint32_t b = i % Span;
        words[(b * atoms) + atom] = line[u].x;
        words[((b + Span) * atoms) + atom] = line[u].y;
        words[((b + (2U * Span)) * atoms) + atom] = line[u].z;
        words[((b + (3U * Span)) * atoms) + atom] = line[u].w;
      }
    }
  }
}
// A staged block's rows and regions in shared memory: 4 · Span rows of K / kScaleBlock bytes.
template <class D = Nvfp4Atoms>
LLMP_DECODE_HD constexpr std::uint64_t StagedBytes(std::uint64_t k, int span, int regions) {
  return static_cast<std::uint64_t>(regions) * 4U * static_cast<std::uint64_t>(span) *
         (k / StagedAtomsTraits<D>::kScaleBlock);
}

// The staged sums (F7f round 3). Each warp takes Outs output rows (slots
// warp + 8 · o) of Regions weights (2: a GLU's gate and up, one output row
// each), Cols input rows. A lane's codes are fetched Depth segments ahead
// of their sums, double-buffered, and the first Depth are fetched before the
// block stages its scales, so the staging round trip overlaps the first code
// loads. Each output row's sum is the decoders' fmaf sequence (a lane's
// segments in k order, a segment's 16 values in order, then WarpSum):
// Nvfp4Atoms' or Mxfp8Atoms' bits.
//
// Staged false (round 4): no staging prologue or barrier; each lane fetches
// its segments' scale bytes from the atoms in global memory with their
// codes, Depth segments ahead. A block's warps still take rows that share
// atom sectors, so a sector one warp misses on is in L1 for the others.
template <class D, int Span, int Cols, int Outs, int Regions, int Depth, bool Staged = true,
          bool CoopX = false>
__global__ void __launch_bounds__(kVectorWarps * 32) StagedAtomsKernel(const Args a) {
  static_assert(Span * 4 == kVectorWarps * Outs && Depth >= 1);
  static_assert(Regions == 1 || Regions == 2);
  static_assert(!CoopX || (Cols == 4 && Depth <= 2 && Staged));
  using Traits = StagedAtomsTraits<D>;
  DecodePdlSync();
  float4* const smem_x =
      CoopX ? reinterpret_cast<float4*>(StagedScales() + StagedBytes<D>(a.w.k, Span, Regions))
            : nullptr;
  const auto load_x_tile = [&](std::uint32_t tile_seg0) {
    if constexpr (CoopX) {
      const std::uint32_t k0 = tile_seg0 * kSegment;
      const std::uint32_t rem_vec4 =
          (a.w.k > k0) ? min(static_cast<std::uint32_t>(kCoopXTileVec4), (a.w.k - k0) >> 2U) : 0U;
      constexpr std::uint32_t kTotalVec4 = Cols * kCoopXTileVec4;
      constexpr std::uint32_t kThreads = kVectorWarps * 32U;
#pragma unroll
      for (std::uint32_t idx = threadIdx.x; idx < kTotalVec4; idx += kThreads) {
        const std::uint32_t t = idx >> 8U;
        const std::uint32_t f4 = idx & 255U;
        if (t < a.rows && f4 < rem_vec4) {
          const auto* src = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + k0);
          smem_x[(t * kCoopXTileVec4) + SwizzleX4(f4)] = src[f4];
        }
      }
    }
  };
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const bool cold =
      (static_cast<std::uint64_t>(a.outputs) * a.w.row_bytes * Regions) > kColdWeightBytes;
  // StagedAtomsFit: whole atoms, so every slot's output exists.
  std::uint32_t n[Outs];
  const std::uint8_t* code[Regions][Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    n[o] = StagedOutput<Span>(blockIdx.x, warp + (kVectorWarps * static_cast<std::uint32_t>(o)));
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
      const Operand& p = r == 0 ? a.w : a.w2;
      const std::uint32_t first = r == 0 ? a.first : a.first2;
      code[r][o] = p.data + (static_cast<std::uint64_t>(first + n[o]) * p.row_bytes);
    }
  }
  const std::uint32_t segs = a.w.k / kSegment;
  const std::uint32_t blocks = a.w.k / Traits::kScaleBlock;  // a staged row's scale bytes
  // A slot's scale row: slot = row % Span + Span · ((row % 128) / 32), the
  // same for every region (each region's base rows are multiples of 128).
  const std::uint8_t* scale[Regions][Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t slot = (n[o] % Span) + (Span * ((n[o] % kStagedRows) / 32U));
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
      if constexpr (Staged) {
        scale[r][o] = StagedScales() + ((((r * 4U * Span) + slot) * blocks));
      } else {
        scale[r][o] = nullptr;
      }
    }
  }
  // A fetched segment: its code bytes and (Staged false) its scale byte.
  struct Fetched {
    typename Traits::CodeWord c;
    std::uint32_t s;
  };
  // The Depth segments at, at + 32, ... of every row; Guarded past K (the
  // last, partial group only: a whole group's fetch carries no select, so
  // its loads issue ahead of the sums without per-segment predicates).
  const auto fetch = [&]<bool Guarded>(std::uint32_t at, Fetched(&c)[Depth][Regions][Outs]) {
#pragma unroll
    for (int u = 0; u < Depth; ++u) {
      const std::uint32_t seg = at + (32U * static_cast<std::uint32_t>(u));
      const bool in = !Guarded || seg < segs;
#pragma unroll
      for (int r = 0; r < Regions; ++r) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          if (in) {
            const std::uint8_t* ptr = code[r][o] + (seg * Traits::kSegBytes);
            if constexpr (std::is_same_v<typename Traits::CodeWord, uint4>) {
              c[u][r][o].c = cold ? LoadStream128(ptr) : __ldg(reinterpret_cast<const uint4*>(ptr));
            } else {
              c[u][r][o].c = cold ? LoadStream64(ptr) : __ldg(reinterpret_cast<const uint2*>(ptr));
            }
          } else {
            c[u][r][o].c = Traits::ZeroCode();
          }
          if constexpr (!Staged) {
            const Operand& p = r == 0 ? a.w : a.w2;
            const std::uint32_t first = r == 0 ? a.first : a.first2;
            if (in) {
              const std::uint8_t* sp =
                  p.scales + AtomOffset(first + n[o], Traits::ScaleIndex(seg), blocks);
              c[u][r][o].s = cold ? LoadStream8(sp) : Byte(sp);
            } else {
              c[u][r][o].s = 0U;
            }
          }
        }
      }
    }
  };
  // Groups every lane completes without a guard: whole rounds of 32
  // segments, Depth a group.
  const std::uint32_t whole = (segs / 32U) / Depth;
  Fetched cur[Depth][Regions][Outs];
  if (whole > 0) {
    fetch.template operator()<false>(lane, cur);
  } else {
    fetch.template operator()<true>(lane, cur);
  }
  if constexpr (Staged) {
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
      StageAtoms<D, Span>(r == 0 ? a.w : a.w2, r == 0 ? a.first : a.first2, blockIdx.x,
                          StagedScales() + StagedBytes<D>(a.w.k, Span, r), cold);
    }
    if constexpr (CoopX) {
      load_x_tile(0U);
    }
    __syncthreads();
  }
  float acc[Regions][Outs][Cols];
#pragma unroll
  for (int r = 0; r < Regions; ++r) {
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
#pragma unroll
      for (int t = 0; t < Cols; ++t) acc[r][o][t] = 0.0f;
    }
  }
  float rscale[Regions][Outs];
  if constexpr (PreScaledRowScale<D>::value) {
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
      const Operand& p = r == 0 ? a.w : a.w2;
      const std::uint32_t first = r == 0 ? a.first : a.first2;
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        rscale[r][o] = RowScale(p, first + n[o]);
      }
    }
  }
  const float* x2 = Regions == 2 && a.x2 != nullptr ? a.x2 : a.x;
  // A segment's block scales, decoded before its sums so the sums stay branch-free.
  const auto scales = [&](std::uint32_t seg, const Fetched(&c)[Regions][Outs],
                          float (&sc)[Regions][Outs]) {
    const std::uint32_t si = Traits::ScaleIndex(seg);
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        if constexpr (Staged) {
          sc[r][o] = Traits::Scale(scale[r][o][si]);
        } else {
          sc[r][o] = Traits::Scale(c[r][o].s);
        }
      }
    }
  };
  const auto load_xa = [&](int t, std::uint32_t seg, int q) -> float4 {
    const std::uint32_t row =
        static_cast<std::uint32_t>(t) < a.rows ? static_cast<std::uint32_t>(t) : 0U;
    if constexpr (CoopX) {
      const std::uint32_t local_seg = seg & (kCoopXTileSegs - 1U);
      const std::uint32_t f4 = (local_seg * 4U) + static_cast<std::uint32_t>(q);
      return smem_x[(row * kCoopXTileVec4) + SwizzleX4(f4)];
    } else {
      const std::uint64_t off = (static_cast<std::uint64_t>(row) * a.x_stride) + (seg * kSegment);
      return *(reinterpret_cast<const float4*>(a.x + off) + q);
    }
  };
  // One segment's sums from its fetched codes `c` and scales `sc`. Input
  // rows past a.rows re-read row 0 (their sums are never written), so the
  // sums carry no branch.
  const auto sum = [&](std::uint32_t seg, const Fetched(&c)[Regions][Outs],
                       const float (&sc)[Regions][Outs]) {
    if constexpr (std::is_same_v<D, Mxfp8Atoms>) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float4 xa[Cols];
        float4 xb[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          xa[t] = load_xa(t, seg, q);
          if constexpr (Regions == 2) {
            if constexpr (CoopX) {
              xb[t] = xa[t];
            } else {
              const std::uint64_t row = static_cast<std::uint32_t>(t) < a.rows ? t : 0U;
              const std::uint64_t off = (row * a.x_stride) + (seg * kSegment);
              xb[t] = x2 != a.x ? *(reinterpret_cast<const float4*>(x2 + off) + q) : xa[t];
            }
          }
        }
#pragma unroll
        for (int r = 0; r < Regions; ++r) {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const uint4 raw = c[r][o].c;
            const std::uint32_t word = q == 0 ? raw.x : (q == 1 ? raw.y : (q == 2 ? raw.z : raw.w));
            float w4[4];
            UnpackE4m3x4(word, sc[r][o], w4);
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              const float4 x = (r == 0) ? xa[t] : xb[t];
              float s = acc[r][o][t];
              s = fmaf(w4[0], x.x, s);
              s = fmaf(w4[1], x.y, s);
              s = fmaf(w4[2], x.z, s);
              s = fmaf(w4[3], x.w, s);
              acc[r][o][t] = s;
            }
          }
        }
      }
    } else if constexpr (Regions * Outs >= 8) {
#if defined(LLMP_PRECISION_E2M1_CVT)
      __half2 sc2[Regions][Outs];
#pragma unroll
      for (int r = 0; r < Regions; ++r) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) sc2[r][o] = __float2half2_rn(sc[r][o]);
      }
#endif
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float4 xa[Cols];
        float4 xb[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          xa[t] = load_xa(t, seg, q);
          if constexpr (Regions == 2) {
            if constexpr (CoopX) {
              xb[t] = xa[t];
            } else {
              const std::uint64_t row = static_cast<std::uint32_t>(t) < a.rows ? t : 0U;
              const std::uint64_t off = (row * a.x_stride) + (seg * kSegment);
              xb[t] = x2 != a.x ? *(reinterpret_cast<const float4*>(x2 + off) + q) : xa[t];
            }
          }
        }
#pragma unroll
        for (int r = 0; r < Regions; ++r) {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint32_t word = (q < 2) ? c[r][o].c.x : c[r][o].c.y;
            const std::uint32_t b0 = (word >> (16 * (q & 1))) & 0xFFU;
            const std::uint32_t b1 = (word >> ((16 * (q & 1)) + 8)) & 0xFFU;
#if defined(LLMP_PRECISION_E2M1_CVT)
            const float2 f0 = __half22float2(__hmul2(precision::E2m1x2(b0), sc2[r][o]));
            const float2 f1 = __half22float2(__hmul2(precision::E2m1x2(b1), sc2[r][o]));
            float w0 = f0.x, w1 = f0.y, w2 = f1.x, w3 = f1.y;
#else
            float w0 = E2m1(b0 & 15U) * sc[r][o];
            float w1 = E2m1(b0 >> 4U) * sc[r][o];
            float w2 = E2m1(b1 & 15U) * sc[r][o];
            float w3 = E2m1(b1 >> 4U) * sc[r][o];
#endif
            if constexpr (PreScaledRowScale<D>::value) {
              const float ts = rscale[r][o];
              w0 = __fmul_rn(w0, ts);
              w1 = __fmul_rn(w1, ts);
              w2 = __fmul_rn(w2, ts);
              w3 = __fmul_rn(w3, ts);
            }
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              const float4 x = (r == 0) ? xa[t] : xb[t];
              float s = acc[r][o][t];
              s = fmaf(w0, x.x, s);
              s = fmaf(w1, x.y, s);
              s = fmaf(w2, x.z, s);
              s = fmaf(w3, x.w, s);
              acc[r][o][t] = s;
            }
          }
        }
      }
    } else {
      Values w[Regions][Outs];
#pragma unroll
      for (int r = 0; r < Regions; ++r) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          Fp4Pairs(c[r][o].c.x, c[r][o].c.y, sc[r][o], w[r][o]);
          if constexpr (PreScaledRowScale<D>::value) {
            const float ts = rscale[r][o];
#pragma unroll
            for (int i = 0; i < static_cast<int>(kSegment); ++i) {
              w[r][o][i] = __fmul_rn(w[r][o][i], ts);
            }
          }
        }
      }
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        const std::uint64_t row = static_cast<std::uint32_t>(t) < a.rows ? t : 0U;
        const std::uint64_t off = (row * a.x_stride) + (seg * kSegment);
        const auto* xq = reinterpret_cast<const float4*>(x2 + off);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float4 xa = load_xa(t, seg, q);
          const float4 xb = (!CoopX && Regions == 2 && x2 != a.x) ? xq[q] : xa;
#pragma unroll
          for (int r = 0; r < Regions; ++r) {
            const float4 x = r == 0 ? xa : xb;
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              float s = acc[r][o][t];
              s = fmaf(w[r][o][4 * q], x.x, s);
              s = fmaf(w[r][o][(4 * q) + 1], x.y, s);
              s = fmaf(w[r][o][(4 * q) + 2], x.z, s);
              s = fmaf(w[r][o][(4 * q) + 3], x.w, s);
              acc[r][o][t] = s;
            }
          }
        }
      }
    }
  };
  // Whole groups carry no per-segment guard, so the compiler can issue a
  // group's input loads ahead of its first sums (the pipelined
  // VectorKernel's schedule). The last whole group's prefetch (the tail
  // group, guarded) is peeled out of the loop, which keeps the loop body
  // to the unguarded form; the tail's sums are guarded. Segments stay in k
  // order a lane either way.
  const auto group = [&](std::uint32_t at, const Fetched(&c)[Depth][Regions][Outs]) {
    if constexpr (Regions * Outs * Depth >= 16) {
#pragma unroll
      for (int u = 0; u < Depth; ++u) {
        const std::uint32_t seg = at + (32U * static_cast<std::uint32_t>(u));
        float sc[Regions][Outs];
        scales(seg, c[u], sc);
        sum(seg, c[u], sc);
      }
    } else {
      float sc[Depth][Regions][Outs];
#pragma unroll
      for (int u = 0; u < Depth; ++u)
        scales(at + (32U * static_cast<std::uint32_t>(u)), c[u], sc[u]);
#pragma unroll
      for (int u = 0; u < Depth; ++u) sum(at + (32U * static_cast<std::uint32_t>(u)), c[u], sc[u]);
    }
  };
  const auto take = [&](const Fetched(&from)[Depth][Regions][Outs],
                        Fetched(&to)[Depth][Regions][Outs]) {
#pragma unroll
    for (int u = 0; u < Depth; ++u) {
#pragma unroll
      for (int r = 0; r < Regions; ++r) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) to[u][r][o] = from[u][r][o];
      }
    }
  };
  std::uint32_t at = lane;
  for (std::uint32_t g = 0; g + 1 < whole; ++g, at += 32U * Depth) {
    if constexpr (CoopX) {
      if (g > 0U && ((g * Depth) & 1U) == 0U) {
        __syncthreads();
        load_x_tile(g * 32U * Depth);
        __syncthreads();
      }
    }
    Fetched next[Depth][Regions][Outs];
    fetch.template operator()<false>(at + (32U * Depth), next);
    group(at, cur);
    take(next, cur);
  }
  if (whole > 0) {
    if constexpr (CoopX) {
      const std::uint32_t g = whole - 1U;
      if (g > 0U && ((g * Depth) & 1U) == 0U) {
        __syncthreads();
        load_x_tile(g * 32U * Depth);
        __syncthreads();
      }
    }
    Fetched next[Depth][Regions][Outs];
    fetch.template operator()<true>(at + (32U * Depth), next);
    group(at, cur);
    take(next, cur);
    at += 32U * Depth;
  }
  if constexpr (CoopX) {
    const std::uint32_t tail_seg0 = whole * 32U * Depth;
    if (tail_seg0 < segs && whole > 0U && ((whole * Depth) & 1U) == 0U) {
      __syncthreads();
      load_x_tile(tail_seg0);
      __syncthreads();
    }
  }
#pragma unroll
  for (int u = 0; u < Depth; ++u) {
    const std::uint32_t seg = at + (32U * static_cast<std::uint32_t>(u));
    if (seg < segs) {
      float sc[Regions][Outs];
      scales(seg, cur[u], sc);
      sum(seg, cur[u], sc);
    }
  }
  DecodePdlLc();
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const float s0 = PreScaledRowScale<D>::value ? 1.0f : RowScale(a.w, a.first + n[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float g = WarpSum(acc[0][o][t]);
        float out = PreScaledRowScale<D>::value ? g : __fmul_rn(g, s0);
        if constexpr (Regions == 2) {
          const float us = WarpSum(acc[1][o][t]);
          const float u_val =
              PreScaledRowScale<D>::value ? us : (us * RowScale(a.w2, a.first2 + n[o]));
          out = Glu(a.glu, out, u_val, a.limit);
        }
        if (lane == 0) {
          if constexpr (Regions == 1) {
            if (a.c != nullptr) {
              out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n[o]]);
            }
            if (a.relu2) {
              out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
            }
          }
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n[o]] = out;
        }
      }
    }
  }
}

// Pipelined: the K >= 8,192 form (kPipelinedVectorK) for one to four rows, a separate
// instantiation so shorter rows keep the one-segment loop's registers.
inline constexpr std::uint32_t kPipelinedVectorK = 8192;
template <class D, int Cols, class Schedule = OrdinaryVectorSchedule, bool Pipelined = false>
__global__ void __launch_bounds__(kVectorWarps * 32) VectorKernel(const Args a) {
  if constexpr (!Schedule::kProgrammatic) {
    DecodePdlSync();
  }
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n = (blockIdx.x * kVectorWarps) + (threadIdx.x >> 5U);
  if (n >= a.outputs) {
    if constexpr (!Schedule::kProgrammatic) {
      DecodePdlLc();
    }
    return;
  }
  const std::uint32_t row = a.first + n;
  const std::uint32_t segs = a.w.k / kSegment;
  Schedule::Before(a, row, lane);
  float acc[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    acc[t] = 0.0f;
  }
  const auto load = [&](std::uint32_t seg, Values& w) {
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(__MUSACC__)
    if constexpr (std::is_same_v<Schedule, Q8VectorPdlSchedule>) {
      static_assert(std::is_same_v<D, Q8_0Blocks>);
      Q8_0PdlWideBlocks::Load(a.w, row, seg, w);
    } else
#endif
    {
      D::Load(a.w, row, seg, w);
    }
  };
  bool fp8_per_tensor_outer = false;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  if constexpr (std::is_same_v<D, Fp8ScaledSplit>) {
    fp8_per_tensor_outer = (a.w.rows_per_scale == a.w.scale_row_bytes && a.w.pad >= a.w.k);
  }
#endif
  if (fp8_per_tensor_outer) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (std::is_same_v<D, Fp8ScaledSplit>) {
      const std::uint8_t* const wdata = a.w.data + (static_cast<std::uint64_t>(row) * a.w.k);
      const std::uint32_t proj = row < a.w.rows_per_scale ? 0U : (row / a.w.rows_per_scale);
      const float tensor_s = __ldg(reinterpret_cast<const float*>(a.w.scales) + proj);
      for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
        const uint4 raw = Load16(wdata + (static_cast<std::uint64_t>(seg) * kSegment));
        Values w;
        UnpackE4m3x4(raw.x, tensor_s, &w[0]);
        UnpackE4m3x4(raw.y, tensor_s, &w[4]);
        UnpackE4m3x4(raw.z, tensor_s, &w[8]);
        UnpackE4m3x4(raw.w, tensor_s, &w[12]);
        Accumulate<Cols>(a, seg, w, acc, a.x);
      }
    }
#endif
  } else {
    // Pipelined (K of 8,192 or more): several of a lane's segments are loaded
    // before any is summed, so more loads are in flight; each row's sum still
    // takes the segments in k order (the same fmaf sequence, so the same bits
    // as one segment at a time). Shorter rows measured no gain (D3a-h remainder).
    constexpr int kDepth = Pipelined && Cols <= 4 ? 4 : 1;
    std::uint32_t seg = lane;
    if constexpr (kDepth > 1) {
      for (; seg + (32U * (kDepth - 1)) < segs; seg += 32U * kDepth) {
        Values w[kDepth];
#pragma unroll
        for (int u = 0; u < kDepth; ++u) load(seg + (32U * static_cast<std::uint32_t>(u)), w[u]);
#pragma unroll
        for (int u = 0; u < kDepth; ++u)
          Accumulate<Cols>(a, seg + (32U * static_cast<std::uint32_t>(u)), w[u], acc, a.x);
      }
    }
    for (; seg < segs; seg += 32U) {
      Values w;
      load(seg, w);
      Accumulate<Cols>(a, seg, w, acc, a.x);
    }
  }
  if constexpr (Schedule::kProgrammatic) {
    Schedule::After();
  } else {
    DecodePdlLc();
  }
  const float scale = PreScaledRowScale<D>::value ? 1.0f : RowScale(a.w, row);
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) < a.rows) {
      const float s = WarpSum(acc[t]);
      if (lane == 0) {
        float out = PreScaledRowScale<D>::value ? s : __fmul_rn(s, scale);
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

// Several input rows (Q35-C4): VectorKernel's sums, each output row's the
// same fmaf sequence (segments in k order a lane, the row's values in
// segment order, then WarpSum), so the same bits, but each warp computes
// `Outs` adjacent output rows from one load of the input's segment. With
// one output row a warp, every row re-reads all `Cols` input rows' F32
// segments (64 bytes a row a segment beside a 4-bit weight's 8): at four
// input rows that L1 traffic, not the weight's bytes, bounded the product
// (docs/experiments/m35-q35c4). Depth as the pipelined form's: a lane's next
// segments' weights are loaded before any is summed (VectorOutsOf picks it).
// Dedicated low-register per-tensor FP8 split-outs kernel for Cols in {2, 4},
// Outs == 2, Warps in {2, 4}. Separated from VectorOutsKernel so the compiler
// never spills or merges register budgets with block128 or generic D::Load.
// Exact same fmaf sequence per (o, t) as VectorOutsKernel, bit for bit.
template <int Cols, int Outs, int Warps>
__global__ void __launch_bounds__(Warps * 32, Warps == 4 ? 8 : 6)
    Fp8PerTensorSplitOutsKernel(const Args a) {
  static_assert((Cols == 2 || Cols == 4) && Outs == 2 && (Warps == 2 || Warps == 4));
  constexpr bool kCoopX = (Cols == 4);
  constexpr std::uint32_t kTileSegs = 32U;
  constexpr std::uint32_t kTileVec4 = kTileSegs * 4U;  // 128 -> 8 KiB smem_x at Cols=4
  __shared__ __align__(16) float4 smem_x[kCoopX ? (Cols * kTileVec4) : 1];
  DecodePdlSync();
  if (a.outputs == 0U) {
    DecodePdlLc();
    return;
  }
  const std::uint32_t lane = threadIdx.x & 31U;
  constexpr std::uint32_t warps = static_cast<std::uint32_t>(Warps);
  const std::uint32_t n0 = ((blockIdx.x * warps) + (threadIdx.x >> 5U)) * Outs;
  const bool active = n0 < a.outputs;
  if constexpr (!kCoopX) {
    if (!active) {
      DecodePdlLc();
      return;
    }
  }
  const bool cold = (static_cast<std::uint64_t>(a.outputs) * a.w.row_bytes) > kColdWeightBytes;
  const std::uint32_t segs = a.w.k / kSegment;
  const std::uint32_t per_projection = a.w.rows_per_scale;
  std::uint32_t row[Outs];
  const std::uint8_t* wdata[Outs];
  float tensor_s[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    row[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    wdata[o] = a.w.data + (static_cast<std::uint64_t>(row[o]) * a.w.k);
    const std::uint32_t proj = row[o] < per_projection ? 0U : (row[o] / per_projection);
    tensor_s[o] = __ldg(reinterpret_cast<const float*>(a.w.scales) + proj);
  }
  float acc[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
  }
  const auto load_x_tile = [&](std::uint32_t tile_seg0) {
    if constexpr (kCoopX) {
      const std::uint32_t k0 = tile_seg0 * kSegment;
      const std::uint32_t rem_vec4 = (a.w.k > k0) ? min(kTileVec4, (a.w.k - k0) >> 2U) : 0U;
      constexpr std::uint32_t kTotalVec4 = static_cast<std::uint32_t>(Cols) * kTileVec4;
      constexpr std::uint32_t kThreads = Warps * 32U;
#pragma unroll
      for (std::uint32_t idx = threadIdx.x; idx < kTotalVec4; idx += kThreads) {
        const std::uint32_t t = idx >> 7U;
        const std::uint32_t f4 = idx & 127U;
        if (t < a.rows && f4 < rem_vec4) {
          const auto* src = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + k0);
          smem_x[(t * kTileVec4) + SwizzleX4(f4)] = src[f4];
        }
      }
      __syncthreads();
    }
  };
  const auto read_x4 = [&](int t, std::uint32_t s, std::uint32_t local_seg, int q) -> float4 {
    if constexpr (kCoopX) {
      const std::uint32_t f4 = (local_seg * 4U) + static_cast<std::uint32_t>(q);
      return smem_x[(static_cast<std::uint32_t>(t) * kTileVec4) + SwizzleX4(f4)];
    } else {
      return __ldg(reinterpret_cast<const float4*>(
                       a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (s * kSegment)) +
                   q);
    }
  };
  uint4 cur_raw[Outs];
  if (active && lane < segs) {
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* ptr = wdata[o] + (static_cast<std::uint64_t>(lane) * kSegment);
      cur_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
    }
  }
  const auto step = [&](std::uint32_t seg, std::uint32_t local_seg) {
    const std::uint32_t next_seg = seg + 32U;
    uint4 nxt_raw[Outs];
    if (next_seg < segs) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint8_t* ptr = wdata[o] + (static_cast<std::uint64_t>(next_seg) * kSegment);
        nxt_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
      }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint32_t word =
            q == 0 ? cur_raw[o].x
                   : (q == 1 ? cur_raw[o].y : (q == 2 ? cur_raw[o].z : cur_raw[o].w));
        float w4[4];
        UnpackE4m3x4(word, tensor_s[o], w4);
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const float4 xv = read_x4(t, seg, local_seg, q);
            float s = acc[o][t];
            s = fmaf(w4[0], xv.x, s);
            s = fmaf(w4[1], xv.y, s);
            s = fmaf(w4[2], xv.z, s);
            s = fmaf(w4[3], xv.w, s);
            acc[o][t] = s;
          }
        }
      }
    }
    if (next_seg < segs) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) cur_raw[o] = nxt_raw[o];
    }
  };
  if constexpr (kCoopX) {
    for (std::uint32_t tile_seg0 = 0; tile_seg0 < segs; tile_seg0 += kTileSegs) {
      if (tile_seg0 > 0U) __syncthreads();
      load_x_tile(tile_seg0);
      const std::uint32_t s = tile_seg0 + lane;
      if (active && s < segs) {
        step(s, lane);
      }
    }
  } else {
    for (std::uint32_t s = lane; s < segs; s += 32U) {
      step(s, 0U);
    }
  }
  DecodePdlLc();
  if constexpr (kCoopX) {
    if (!active) return;
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float scale = RowScale(a.w, row[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s = WarpSum(acc[o][t]);
        if (lane == 0 && n < a.outputs) {
          float out = __fmul_rn(s, scale);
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

template <class D, int Cols, int Outs, int Depth, int Warps = kVectorWarps>
__global__ void __launch_bounds__(
    Warps * 32,
    (std::is_same_v<D, Fp8ScaledSplit> && Warps == 4 && Outs <= 2 && (Cols == 2 || Cols == 4))
        ? 6
        : ((Cols >= 16) ? 4 : (Warps == 4 ? 4 : (Warps == 2 ? 6 : 2))))
    VectorOutsKernel(const Args a) {
  static_assert(Outs >= 1 && Cols > 1 && Depth >= 1);
  static_assert(Warps == 2 || Warps == 4 || Warps == kVectorWarps);
  constexpr bool kCoopX = (Cols >= 4);
  constexpr bool kSmallTile4 = (Cols == 4 && Outs <= 2 && Depth == 1);
  constexpr std::uint32_t kTileSegs = (Cols == 4 && !kSmallTile4) ? 64U : 32U;
  constexpr std::uint32_t kTileVec4 = kTileSegs * 4U;  // 256 at Cols=4 (Outs>2), 128 otherwise
  constexpr std::uint32_t kTileVec4Shift = (Cols == 4 && !kSmallTile4) ? 8U : 7U;
  constexpr std::uint32_t kTileVec4Mask = kTileVec4 - 1U;
  constexpr int kTilePasses = static_cast<int>(kTileSegs / 32U);
  static_assert(!kCoopX || Depth == 1 || kTilePasses >= 2);
  __shared__ __align__(16) float4 smem_x[kCoopX ? (Cols * kTileVec4) : 1];
  DecodePdlSync();
  if (a.outputs == 0U) {
    DecodePdlLc();
    return;
  }
  const std::uint32_t lane = threadIdx.x & 31U;
  constexpr std::uint32_t warps = static_cast<std::uint32_t>(Warps);
  const std::uint32_t n0 = ((blockIdx.x * warps) + (threadIdx.x >> 5U)) * Outs;
  const bool active = n0 < a.outputs;
  if constexpr (!kCoopX) {
    if (!active) {
      DecodePdlLc();
      return;
    }
  }
  const bool cold = (static_cast<std::uint64_t>(a.outputs) * a.w.row_bytes) > kColdWeightBytes;
  const std::uint32_t segs = a.w.k / kSegment;
  // Rows past the product's outputs repeat its last row (read, never written).
  std::uint32_t row[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    row[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
  }
  float acc[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
  }
  const auto load_x_tile = [&](std::uint32_t tile_seg0) {
    if constexpr (kCoopX) {
      const std::uint32_t k0 = tile_seg0 * kSegment;
      const std::uint32_t rem_vec4 = (a.w.k > k0) ? min(kTileVec4, (a.w.k - k0) >> 2U) : 0U;
      constexpr std::uint32_t kTotalVec4 = static_cast<std::uint32_t>(Cols) * kTileVec4;
      constexpr std::uint32_t kThreads = Warps * 32U;
#pragma unroll
      for (std::uint32_t idx = threadIdx.x; idx < kTotalVec4; idx += kThreads) {
        const std::uint32_t t = idx >> kTileVec4Shift;
        const std::uint32_t f4 = idx & kTileVec4Mask;
        if (t < a.rows && f4 < rem_vec4) {
          const auto* src = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + k0);
          smem_x[(t * kTileVec4) + SwizzleX4(f4)] = src[f4];
        }
      }
      __syncthreads();
    }
  };
  const auto read_x4 = [&](int t, std::uint32_t s, std::uint32_t local_seg, int q) -> float4 {
    if constexpr (kCoopX) {
      const std::uint32_t f4 = (local_seg * 4U) + static_cast<std::uint32_t>(q);
      return smem_x[(static_cast<std::uint32_t>(t) * kTileVec4) + SwizzleX4(f4)];
    } else {
      return __ldg(reinterpret_cast<const float4*>(
                       a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (s * kSegment)) +
                   q);
    }
  };
  const auto run_tiles = [&](auto&& step) {
    if constexpr (kCoopX) {
      for (std::uint32_t tile_seg0 = 0; tile_seg0 < segs; tile_seg0 += kTileSegs) {
        if (tile_seg0 > 0U) __syncthreads();
        load_x_tile(tile_seg0);
#pragma unroll
        for (int pass = 0; pass < kTilePasses; ++pass) {
          const std::uint32_t local_seg = (static_cast<std::uint32_t>(pass) * 32U) + lane;
          const std::uint32_t s = tile_seg0 + local_seg;
          if (active && s < segs) {
            step(s, local_seg);
          }
        }
      }
    } else {
      for (std::uint32_t s = lane; s < segs; s += 32U) {
        step(s, 0U);
      }
    }
  };
  const auto accumulate = [&](std::uint32_t s, std::uint32_t local_seg, const Values(&w)[Outs]) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float4 x = read_x4(t, s, local_seg, q);
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            float acc_s = acc[o][t];
            acc_s = fmaf(w[o][4 * q], x.x, acc_s);
            acc_s = fmaf(w[o][(4 * q) + 1], x.y, acc_s);
            acc_s = fmaf(w[o][(4 * q) + 2], x.z, acc_s);
            acc_s = fmaf(w[o][(4 * q) + 3], x.w, acc_s);
            acc[o][t] = acc_s;
          }
        }
      }
    }
  };
  if constexpr (std::is_same_v<D, Fp8ScaledSplit> && Depth == 1) {
    // Low-register FP8 path: keep packed uint4 codes (16 regs/stage for Outs=4
    // instead of 64 floats) and unpack 4 values at a time per x float4 chunk.
    // On Blackwell (sm_120+, where VectorOutsKernel is dispatched), split
    // per_tensor from block128 and prefetch 2 stages ahead (seg+32, seg+64;
    // 128 B/lane in flight across kCoopX tile boundaries). Exact same fmaf
    // sequence per (o, t), bit for bit.
    const std::uint32_t per_projection = a.w.rows_per_scale;
    const std::uint32_t block_rows = a.w.scale_row_bytes;
    const std::uint32_t block_cols = a.w.pad;
    const bool per_tensor = (per_projection == block_rows && block_cols >= a.w.k);
    const bool block128 = (!per_tensor && block_rows == 128U && block_cols == 128U &&
                           (per_projection & 127U) == 0U && (a.w.k & 127U) == 0U);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr bool kTwoStage = !(Warps == 4 && Outs <= 2 && (Cols == 2 || Cols == 4));
    if (per_tensor) {
      const std::uint8_t* wdata[Outs];
      float tensor_s[Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        wdata[o] = a.w.data + (static_cast<std::uint64_t>(row[o]) * a.w.k);
        const std::uint32_t proj = row[o] < per_projection ? 0U : (row[o] / per_projection);
        tensor_s[o] = __ldg(reinterpret_cast<const float*>(a.w.scales) + proj);
      }
      if constexpr (kTwoStage) {
        uint4 cur_raw[Outs];
        uint4 nxt1_raw[Outs];
        if (active && lane < segs) {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint8_t* ptr = wdata[o] + (static_cast<std::uint64_t>(lane) * kSegment);
            cur_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
          }
          if (lane + 32U < segs) {
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              const std::uint8_t* ptr =
                  wdata[o] + (static_cast<std::uint64_t>(lane + 32U) * kSegment);
              nxt1_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
            }
          }
        }
        run_tiles([&](std::uint32_t seg, std::uint32_t local_seg) {
          const std::uint32_t pref_seg = seg + 64U;
          uint4 nxt2_raw[Outs];
          if (pref_seg < segs) {
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              const std::uint8_t* ptr =
                  wdata[o] + (static_cast<std::uint64_t>(pref_seg) * kSegment);
              nxt2_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
            }
          }
          const auto run_q = [&](int q) {
            float w4[Outs][4];
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              const std::uint32_t word =
                  q == 0 ? cur_raw[o].x
                         : (q == 1 ? cur_raw[o].y : (q == 2 ? cur_raw[o].z : cur_raw[o].w));
              UnpackE4m3x4(word, tensor_s[o], w4[o]);
            }
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const float4 xv = read_x4(t, seg, local_seg, q);
#pragma unroll
                for (int o = 0; o < Outs; ++o) {
                  float s = acc[o][t];
                  s = fmaf(w4[o][0], xv.x, s);
                  s = fmaf(w4[o][1], xv.y, s);
                  s = fmaf(w4[o][2], xv.z, s);
                  s = fmaf(w4[o][3], xv.w, s);
                  acc[o][t] = s;
                }
              }
            }
          };
          if constexpr (Cols >= 8) {
#pragma unroll 1
            for (int q = 0; q < 4; ++q) run_q(q);
          } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) run_q(q);
          }
          if (seg + 32U < segs) {
#pragma unroll
            for (int o = 0; o < Outs; ++o) cur_raw[o] = nxt1_raw[o];
          }
          if (pref_seg < segs) {
#pragma unroll
            for (int o = 0; o < Outs; ++o) nxt1_raw[o] = nxt2_raw[o];
          }
        });
      } else {
        uint4 cur_raw[Outs];
        if (active && lane < segs) {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint8_t* ptr = wdata[o] + (static_cast<std::uint64_t>(lane) * kSegment);
            cur_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
          }
        }
        run_tiles([&](std::uint32_t seg, std::uint32_t local_seg) {
          const std::uint32_t next_seg = seg + 32U;
          uint4 nxt_raw[Outs];
          if (next_seg < segs) {
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              const std::uint8_t* ptr =
                  wdata[o] + (static_cast<std::uint64_t>(next_seg) * kSegment);
              nxt_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
            }
          }
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            float w4[Outs][4];
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              const std::uint32_t word =
                  q == 0 ? cur_raw[o].x
                         : (q == 1 ? cur_raw[o].y : (q == 2 ? cur_raw[o].z : cur_raw[o].w));
              UnpackE4m3x4(word, tensor_s[o], w4[o]);
            }
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const float4 xv = read_x4(t, seg, local_seg, q);
#pragma unroll
                for (int o = 0; o < Outs; ++o) {
                  float s = acc[o][t];
                  s = fmaf(w4[o][0], xv.x, s);
                  s = fmaf(w4[o][1], xv.y, s);
                  s = fmaf(w4[o][2], xv.z, s);
                  s = fmaf(w4[o][3], xv.w, s);
                  acc[o][t] = s;
                }
              }
            }
          }
          if (next_seg < segs) {
#pragma unroll
            for (int o = 0; o < Outs; ++o) cur_raw[o] = nxt_raw[o];
          }
        });
      }
    } else if (block128) {
      const std::uint8_t* wdata[Outs];
      const float* wscale_row[Outs];
      const std::uint32_t grid_cols = a.w.k >> 7U;
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        wdata[o] = a.w.data + (static_cast<std::uint64_t>(row[o]) * a.w.k);
        wscale_row[o] = reinterpret_cast<const float*>(a.w.scales) +
                        (static_cast<std::uint64_t>(row[o] >> 7U) * grid_cols);
      }
      if constexpr (kTwoStage) {
        uint4 cur_raw[Outs];
        uint4 nxt1_raw[Outs];
        float cur_sc[Outs];
        float nxt1_sc[Outs];
        if (active && lane < segs) {
          const std::uint32_t init_col_blk = (lane * kSegment) >> 7U;
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint8_t* ptr = wdata[o] + (static_cast<std::uint64_t>(lane) * kSegment);
            cur_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
            cur_sc[o] = __ldg(wscale_row[o] + init_col_blk);
          }
          if (lane + 32U < segs) {
            const std::uint32_t nxt1_col_blk = ((lane + 32U) * kSegment) >> 7U;
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              const std::uint8_t* ptr =
                  wdata[o] + (static_cast<std::uint64_t>(lane + 32U) * kSegment);
              nxt1_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
              nxt1_sc[o] = __ldg(wscale_row[o] + nxt1_col_blk);
            }
          }
        }
        run_tiles([&](std::uint32_t seg, std::uint32_t local_seg) {
          const std::uint32_t pref_seg = seg + 64U;
          uint4 nxt2_raw[Outs];
          float nxt2_sc[Outs];
          if (pref_seg < segs) {
            const std::uint32_t pref_col_blk = (pref_seg * kSegment) >> 7U;
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              const std::uint8_t* ptr =
                  wdata[o] + (static_cast<std::uint64_t>(pref_seg) * kSegment);
              nxt2_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
              nxt2_sc[o] = __ldg(wscale_row[o] + pref_col_blk);
            }
          }
          const auto run_q = [&](int q) {
            float w4[Outs][4];
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              const std::uint32_t word =
                  q == 0 ? cur_raw[o].x
                         : (q == 1 ? cur_raw[o].y : (q == 2 ? cur_raw[o].z : cur_raw[o].w));
              UnpackE4m3x4(word, cur_sc[o], w4[o]);
            }
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const float4 xv = read_x4(t, seg, local_seg, q);
#pragma unroll
                for (int o = 0; o < Outs; ++o) {
                  float s = acc[o][t];
                  s = fmaf(w4[o][0], xv.x, s);
                  s = fmaf(w4[o][1], xv.y, s);
                  s = fmaf(w4[o][2], xv.z, s);
                  s = fmaf(w4[o][3], xv.w, s);
                  acc[o][t] = s;
                }
              }
            }
          };
          if constexpr (Cols >= 8) {
#pragma unroll 1
            for (int q = 0; q < 4; ++q) run_q(q);
          } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) run_q(q);
          }
          if (seg + 32U < segs) {
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              cur_raw[o] = nxt1_raw[o];
              cur_sc[o] = nxt1_sc[o];
            }
          }
          if (pref_seg < segs) {
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              nxt1_raw[o] = nxt2_raw[o];
              nxt1_sc[o] = nxt2_sc[o];
            }
          }
        });
      } else {
        uint4 cur_raw[Outs];
        float cur_sc[Outs];
        if (active && lane < segs) {
          const std::uint32_t init_col_blk = (lane * kSegment) >> 7U;
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint8_t* ptr = wdata[o] + (static_cast<std::uint64_t>(lane) * kSegment);
            cur_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
            cur_sc[o] = __ldg(wscale_row[o] + init_col_blk);
          }
        }
        run_tiles([&](std::uint32_t seg, std::uint32_t local_seg) {
          const std::uint32_t next_seg = seg + 32U;
          uint4 nxt_raw[Outs];
          float nxt_sc[Outs];
          if (next_seg < segs) {
            const std::uint32_t nxt_col_blk = (next_seg * kSegment) >> 7U;
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              const std::uint8_t* ptr =
                  wdata[o] + (static_cast<std::uint64_t>(next_seg) * kSegment);
              nxt_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
              nxt_sc[o] = __ldg(wscale_row[o] + nxt_col_blk);
            }
          }
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            float w4[Outs][4];
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              const std::uint32_t word =
                  q == 0 ? cur_raw[o].x
                         : (q == 1 ? cur_raw[o].y : (q == 2 ? cur_raw[o].z : cur_raw[o].w));
              UnpackE4m3x4(word, cur_sc[o], w4[o]);
            }
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const float4 xv = read_x4(t, seg, local_seg, q);
#pragma unroll
                for (int o = 0; o < Outs; ++o) {
                  float s = acc[o][t];
                  s = fmaf(w4[o][0], xv.x, s);
                  s = fmaf(w4[o][1], xv.y, s);
                  s = fmaf(w4[o][2], xv.z, s);
                  s = fmaf(w4[o][3], xv.w, s);
                  acc[o][t] = s;
                }
              }
            }
          }
          if (next_seg < segs) {
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              cur_raw[o] = nxt_raw[o];
              cur_sc[o] = nxt_sc[o];
            }
          }
        });
      }
#else
    if (per_tensor || block128) {
      const std::uint8_t* wdata[Outs];
      const float* wscale_row[Outs];
      float tensor_s[Outs];
      const std::uint32_t grid_cols = a.w.k >> 7U;
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        wdata[o] = a.w.data + (static_cast<std::uint64_t>(row[o]) * a.w.k);
        if (per_tensor) {
          const std::uint32_t proj = row[o] < per_projection ? 0U : (row[o] / per_projection);
          tensor_s[o] = __ldg(reinterpret_cast<const float*>(a.w.scales) + proj);
          wscale_row[o] = nullptr;
        } else {
          tensor_s[o] = 0.0f;
          wscale_row[o] = reinterpret_cast<const float*>(a.w.scales) +
                          (static_cast<std::uint64_t>(row[o] >> 7U) * grid_cols);
        }
      }
      uint4 cur_raw[Outs];
      float cur_sc[Outs];
      if (active && lane < segs) {
        const std::uint32_t init_col_blk = (lane * kSegment) >> 7U;
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint8_t* ptr = wdata[o] + (static_cast<std::uint64_t>(lane) * kSegment);
          cur_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
          cur_sc[o] = per_tensor ? tensor_s[o] : __ldg(wscale_row[o] + init_col_blk);
        }
      }
      run_tiles([&](std::uint32_t seg, std::uint32_t local_seg) {
        const std::uint32_t next_seg = seg + 32U;
        uint4 nxt_raw[Outs];
        float nxt_sc[Outs];
        if (next_seg < segs) {
          const std::uint32_t nxt_col_blk = (next_seg * kSegment) >> 7U;
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint8_t* ptr = wdata[o] + (static_cast<std::uint64_t>(next_seg) * kSegment);
            nxt_raw[o] = cold ? LoadStream128(ptr) : Load16(ptr);
            nxt_sc[o] = per_tensor ? tensor_s[o] : __ldg(wscale_row[o] + nxt_col_blk);
          }
        }
        const auto run_q = [&](int q) {
          float w4[Outs][4];
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint32_t word =
                q == 0 ? cur_raw[o].x
                       : (q == 1 ? cur_raw[o].y : (q == 2 ? cur_raw[o].z : cur_raw[o].w));
            UnpackE4m3x4(word, cur_sc[o], w4[o]);
          }
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              const float4 xv = read_x4(t, seg, local_seg, q);
#pragma unroll
              for (int o = 0; o < Outs; ++o) {
                float s = acc[o][t];
                s = fmaf(w4[o][0], xv.x, s);
                s = fmaf(w4[o][1], xv.y, s);
                s = fmaf(w4[o][2], xv.z, s);
                s = fmaf(w4[o][3], xv.w, s);
                acc[o][t] = s;
              }
            }
          }
        };
        if constexpr (Cols >= 8) {
#pragma unroll 1
          for (int q = 0; q < 4; ++q) run_q(q);
        } else {
#pragma unroll
          for (int q = 0; q < 4; ++q) run_q(q);
        }
        if (next_seg < segs) {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            cur_raw[o] = nxt_raw[o];
            cur_sc[o] = nxt_sc[o];
          }
        }
      });
#endif
    } else {
      run_tiles([&](std::uint32_t seg, std::uint32_t local_seg) {
        for (int o = 0; o < Outs; ++o) {
          Values wo;
          D::Load(a.w, row[o], seg, wo);
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const float4 x = read_x4(t, seg, local_seg, q);
                float s = acc[o][t];
                s = fmaf(wo[4 * q], x.x, s);
                s = fmaf(wo[(4 * q) + 1], x.y, s);
                s = fmaf(wo[(4 * q) + 2], x.z, s);
                s = fmaf(wo[(4 * q) + 3], x.w, s);
                acc[o][t] = s;
              }
            }
          }
        }
      });
    }
  } else if constexpr ((std::is_same_v<D, Mxfp8Split> || std::is_same_v<D, Mxfp8Atoms>) &&
                       Depth == 1) {
    // Low-register double-buffered MXFP8 path: keep packed uint4 E4M3 codes
    // and decoded E8M0 scale in registers (20 regs for Outs=4 instead of 64
    // floats) and share each x float4 load across all Outs output rows. Exact
    // same fmaf sequence per (o, t), bit for bit.
    const std::uint8_t* wdata[Outs];
    const std::uint8_t* wscale[Outs];
    const std::uint64_t nblocks = a.w.k / kMxfp8Block;
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      wdata[o] = a.w.data + (static_cast<std::uint64_t>(row[o]) * a.w.row_bytes);
      wscale[o] = a.w.scales + (static_cast<std::uint64_t>(row[o]) * nblocks);
    }
    const auto load_scale = [&](int o, std::uint32_t s_seg) {
      if constexpr (std::is_same_v<D, Mxfp8Atoms>) {
        return E8m0(Byte(a.w.scales + AtomOffset(row[o], s_seg / 2U, nblocks)));
      } else {
        return E8m0(Byte(wscale[o] + (s_seg / 2U)));
      }
    };
    uint4 cur_raw[Outs];
    float cur_sc[Outs];
    if (active && lane < segs) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint8_t* ptr = wdata[o] + (lane * 16U);
        cur_raw[o] = cold ? LoadStream128(ptr) : __ldg(reinterpret_cast<const uint4*>(ptr));
        cur_sc[o] = load_scale(o, lane);
      }
    }
    run_tiles([&](std::uint32_t seg, std::uint32_t local_seg) {
      const std::uint32_t next_seg = seg + 32U;
      uint4 nxt_raw[Outs];
      float nxt_sc[Outs];
      if (next_seg < segs) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint8_t* ptr = wdata[o] + (next_seg * 16U);
          nxt_raw[o] = cold ? LoadStream128(ptr) : __ldg(reinterpret_cast<const uint4*>(ptr));
          nxt_sc[o] = load_scale(o, next_seg);
        }
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float4 xv[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            xv[t] = read_x4(t, seg, local_seg, q);
          }
        }
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint32_t word =
              q == 0 ? cur_raw[o].x
                     : (q == 1 ? cur_raw[o].y : (q == 2 ? cur_raw[o].z : cur_raw[o].w));
          float w4[4];
          UnpackE4m3x4(word, cur_sc[o], w4);
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              float s = acc[o][t];
              s = fmaf(w4[0], xv[t].x, s);
              s = fmaf(w4[1], xv[t].y, s);
              s = fmaf(w4[2], xv[t].z, s);
              s = fmaf(w4[3], xv[t].w, s);
              acc[o][t] = s;
            }
          }
        }
      }
      if (next_seg < segs) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          cur_raw[o] = nxt_raw[o];
          cur_sc[o] = nxt_sc[o];
        }
      }
    });
  } else if constexpr (std::is_same_v<D, Q8_0Blocks> && Depth == 1) {
    // Low-register double-buffered Q8_0 path: keep packed uint4 int8 codes
    // (16 regs for Outs=4 instead of 64 floats) and float scales, sharing
    // each x float4 load across all Outs output rows. Double-buffering hides
    // DRAM latency on Q8_0 weights (+4.4% on Command-R7B C4). Exact same fmaf
    // sequence per (o, t) as VectorKernel<Q8_0Blocks>, bit for bit.
    const std::uint8_t* wdata[Outs];
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      wdata[o] = a.w.data + (static_cast<std::uint64_t>(row[o]) * a.w.row_bytes);
    }
    const auto load_q8 = [](const std::uint8_t* wrow, std::uint32_t s, uint4& packed, float& d) {
      const std::uint8_t* block = wrow + (static_cast<std::uint64_t>(s >> 1U) * kQ8_0BlockBytes);
      d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(block))));
      const std::uint8_t* q = block + 2U + ((s & 1U) * 16U);
      const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(q);
      const auto* aligned = reinterpret_cast<const std::uint32_t*>(addr & ~std::uintptr_t{3});
      const unsigned shift = static_cast<unsigned>((addr & 2U) * 8U);
      const std::uint32_t w0 = __ldg(aligned);
      const std::uint32_t w1 = __ldg(aligned + 1);
      const std::uint32_t w2 = __ldg(aligned + 2);
      const std::uint32_t w3 = __ldg(aligned + 3);
      const std::uint32_t w4 = __ldg(reinterpret_cast<const unsigned short*>(q + 14));
      packed.x = __funnelshift_r(w0, w1, shift);
      packed.y = __funnelshift_r(w1, w2, shift);
      packed.z = __funnelshift_r(w2, w3, shift);
      packed.w = __funnelshift_r(w3, w4, shift);
    };
    uint4 cur_q[Outs];
    float cur_d[Outs];
    if (active && lane < segs) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) load_q8(wdata[o], lane, cur_q[o], cur_d[o]);
    }
    run_tiles([&](std::uint32_t seg, std::uint32_t local_seg) {
      const std::uint32_t next_seg = seg + 32U;
      uint4 nxt_q[Outs];
      float nxt_d[Outs];
      if (next_seg < segs) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) load_q8(wdata[o], next_seg, nxt_q[o], nxt_d[o]);
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float4 xv[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            xv[t] = read_x4(t, seg, local_seg, q);
          }
        }
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint32_t word =
              q == 0 ? cur_q[o].x : (q == 1 ? cur_q[o].y : (q == 2 ? cur_q[o].z : cur_q[o].w));
          const float d = cur_d[o];
          const float w0 = d * static_cast<float>(static_cast<std::int8_t>(word & 0xFFU));
          const float w1 = d * static_cast<float>(static_cast<std::int8_t>((word >> 8U) & 0xFFU));
          const float w2 = d * static_cast<float>(static_cast<std::int8_t>((word >> 16U) & 0xFFU));
          const float w3 = d * static_cast<float>(static_cast<std::int8_t>(word >> 24U));
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              float s = acc[o][t];
              s = fmaf(w0, xv[t].x, s);
              s = fmaf(w1, xv[t].y, s);
              s = fmaf(w2, xv[t].z, s);
              s = fmaf(w3, xv[t].w, s);
              acc[o][t] = s;
            }
          }
        }
      }
      if (next_seg < segs) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          cur_q[o] = nxt_q[o];
          cur_d[o] = nxt_d[o];
        }
      }
    });
  } else if constexpr (std::is_same_v<D, Nvfp4Split>) {
    // Low-register 2-stage pipelined NVFP4 split path: keep packed uint2 codes
    // and packed UE4M3 scale bytes (4 bytes in 1 uint32_t per stage for
    // Outs <= 4) in registers with 2 stages ahead (seg+32, seg+64; 64 B/lane
    // in flight for Outs=4), L1/L2 cached __ldg scale reads, hardware
    // FP8->F16 UE4M3 decode, and unpack 4 values per x float4 chunk. Exact
    // same fmaf order per (o, t).
    static_assert(Outs <= 4);
    const std::uint8_t* wdata[Outs];
    const std::uint8_t* wscale[Outs];
    float rscale[Outs];
    const std::uint64_t nblocks = a.w.k / kNvfp4Block;
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      wdata[o] = a.w.data + (static_cast<std::uint64_t>(row[o]) * a.w.row_bytes);
      wscale[o] = a.w.scales + (static_cast<std::uint64_t>(row[o]) * nblocks);
      rscale[o] = RowScale(a.w, row[o]);
    }
    uint2 cur_c[Outs];
    std::uint32_t cur_sp = 0U;
    uint2 nxt1_c[Outs];
    std::uint32_t nxt1_sp = 0U;
    if (active && lane < segs) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint8_t* ptr = wdata[o] + (lane * 8U);
        cur_c[o] = cold ? LoadStream64(ptr) : __ldg(reinterpret_cast<const uint2*>(ptr));
        cur_sp |= Byte(wscale[o] + lane) << (8 * o);
      }
      if (lane + 32U < segs) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint8_t* ptr = wdata[o] + ((lane + 32U) * 8U);
          nxt1_c[o] = cold ? LoadStream64(ptr) : __ldg(reinterpret_cast<const uint2*>(ptr));
          nxt1_sp |= Byte(wscale[o] + lane + 32U) << (8 * o);
        }
      }
    }
    run_tiles([&](std::uint32_t seg, std::uint32_t local_seg) {
      const std::uint32_t pref_seg = seg + 64U;
      uint2 nxt2_c[Outs];
      std::uint32_t nxt2_sp = 0U;
      if (pref_seg < segs) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint8_t* ptr = wdata[o] + (pref_seg * 8U);
          nxt2_c[o] = cold ? LoadStream64(ptr) : __ldg(reinterpret_cast<const uint2*>(ptr));
          nxt2_sp |= Byte(wscale[o] + pref_seg) << (8 * o);
        }
      }
#if defined(LLMP_PRECISION_E2M1_CVT)
      __half2 sc[Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) sc[o] = Ue4m3Half2((cur_sp >> (8 * o)) & 0xFFU);
#else
      float sc[Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) sc[o] = Ue4m3((cur_sp >> (8 * o)) & 0xFFU);
#endif
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float4 xv[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            xv[t] = read_x4(t, seg, local_seg, q);
          }
        }
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint32_t word = (q < 2) ? cur_c[o].x : cur_c[o].y;
          const std::uint32_t b0 = (word >> (16 * (q & 1))) & 0xFFU;
          const std::uint32_t b1 = (word >> ((16 * (q & 1)) + 8)) & 0xFFU;
#if defined(LLMP_PRECISION_E2M1_CVT)
          const float2 f0 = __half22float2(__hmul2(precision::E2m1x2(b0), sc[o]));
          const float2 f1 = __half22float2(__hmul2(precision::E2m1x2(b1), sc[o]));
          const float ts = rscale[o];
          const float w0 = __fmul_rn(f0.x, ts);
          const float w1 = __fmul_rn(f0.y, ts);
          const float w2 = __fmul_rn(f1.x, ts);
          const float w3 = __fmul_rn(f1.y, ts);
#else
          const float ts = rscale[o];
          const float w0 = __fmul_rn(E2m1(b0 & 15U) * sc[o], ts);
          const float w1 = __fmul_rn(E2m1(b0 >> 4U) * sc[o], ts);
          const float w2 = __fmul_rn(E2m1(b1 & 15U) * sc[o], ts);
          const float w3 = __fmul_rn(E2m1(b1 >> 4U) * sc[o], ts);
#endif
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              float s = acc[o][t];
              s = fmaf(w0, xv[t].x, s);
              s = fmaf(w1, xv[t].y, s);
              s = fmaf(w2, xv[t].z, s);
              s = fmaf(w3, xv[t].w, s);
              acc[o][t] = s;
            }
          }
        }
      }
      if (seg + 32U < segs) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) cur_c[o] = nxt1_c[o];
        cur_sp = nxt1_sp;
      }
      if (pref_seg < segs) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) nxt1_c[o] = nxt2_c[o];
        nxt1_sp = nxt2_sp;
      }
    });
  } else if constexpr (std::is_same_v<D, AffineSplit> && Depth == 1) {
    // Low-register 4-bit affine path: keep packed uint2 codes (8 regs for
    // Outs=4 instead of 64 floats), hoist format metadata out of the k loop,
    // and share each x float4 load across all Outs output rows. Exact same
    // fmaf sequence per (o, t), bit for bit.
    if (a.w.bits == 4U && (a.w.scale_type & kAffineFractionalOffset) == 0U) {
      const std::uint8_t scale_elem = a.w.scale_type & kAffineScaleElement;
      const bool zero_point = (a.w.scale_type & kAffineZeroPoint) != 0;
      const bool has_bias = !zero_point && a.w.biases != nullptr;
      const std::uint64_t zero_row = (((a.w.k / a.w.group) * 4U) + 7U) / 8U;
      const bool pow2_group = (a.w.group & (a.w.group - 1U)) == 0U;
      const std::uint32_t gshift =
          pow2_group ? (static_cast<std::uint32_t>(__ffs(a.w.group) - 1) - 4U) : 0U;
      constexpr std::uint32_t kMagic = 0x64006400U;
      run_tiles([&](std::uint32_t seg, std::uint32_t local_seg) {
        const std::uint32_t g = pow2_group ? (seg >> gshift) : ((seg * kSegment) / a.w.group);
        uint2 raw[Outs];
        float sc[Outs];
        float bi[Outs];
        __half2 ctr[Outs];
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint8_t* ptr =
              a.w.data + (static_cast<std::uint64_t>(row[o]) * a.w.row_bytes) + (seg * 8U);
          raw[o] = cold ? LoadStream64(ptr) : __ldg(reinterpret_cast<const uint2*>(ptr));
          const std::uint64_t srow =
              static_cast<std::uint64_t>(row[o]) * static_cast<std::uint64_t>(a.w.scale_row_bytes);
          if (scale_elem == 3U) {
            sc[o] = __ldg(reinterpret_cast<const float*>(a.w.scales + srow + (g * 4U)));
          } else if (scale_elem == 2U) {
            const auto u =
                __ldg(reinterpret_cast<const unsigned short*>(a.w.scales + srow + (g * 2U)));
            sc[o] = __uint_as_float(static_cast<std::uint32_t>(u) << 16U);
          } else {
            const auto u =
                __ldg(reinterpret_cast<const unsigned short*>(a.w.scales + srow + (g * 2U)));
            sc[o] = __half2float(__ushort_as_half(u));
          }
          if (zero_point) {
            std::uint32_t z = 8U;
            if (a.w.biases != nullptr) {
              const std::uint32_t zb =
                  Byte(a.w.biases + (static_cast<std::uint64_t>(row[o]) * zero_row) + (g / 2U));
              z = (g & 1U) != 0 ? (zb >> 4U) & 15U : (zb & 15U);
            }
            const std::uint32_t cb = kMagic | z | (z << 16U);
            memcpy(&ctr[o], &cb, 4);
            bi[o] = 0.0f;
          } else if (has_bias) {
            const std::uint32_t cb = kMagic;
            memcpy(&ctr[o], &cb, 4);
            if (scale_elem == 3U) {
              bi[o] = __ldg(reinterpret_cast<const float*>(a.w.biases + srow + (g * 4U)));
            } else if (scale_elem == 2U) {
              const auto u =
                  __ldg(reinterpret_cast<const unsigned short*>(a.w.biases + srow + (g * 2U)));
              bi[o] = __uint_as_float(static_cast<std::uint32_t>(u) << 16U);
            } else {
              const auto u =
                  __ldg(reinterpret_cast<const unsigned short*>(a.w.biases + srow + (g * 2U)));
              bi[o] = __half2float(__ushort_as_half(u));
            }
          } else {
            const std::uint32_t cb = kMagic;
            memcpy(&ctr[o], &cb, 4);
            bi[o] = 0.0f;
          }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float4 xv[Cols];
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              xv[t] = read_x4(t, seg, local_seg, q);
            }
          }
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint32_t w16 = ((q < 2 ? raw[o].x : raw[o].y) >> ((q & 1) * 16)) & 0xFFFFU;
            float w0, w1, w2, w3;
            if (zero_point) {
              const std::uint32_t m0 = (w16 & 0xFU) | (((w16 >> 4U) & 0xFU) << 16U) | kMagic;
              const std::uint32_t m1 =
                  ((w16 >> 8U) & 0xFU) | (((w16 >> 12U) & 0xFU) << 16U) | kMagic;
              __half2 h0, h1;
              memcpy(&h0, &m0, 4);
              memcpy(&h1, &m1, 4);
              const float2 f0 = __half22float2(__hsub2(h0, ctr[o]));
              const float2 f1 = __half22float2(__hsub2(h1, ctr[o]));
              const float s = sc[o];
              w0 = s * f0.x;
              w1 = s * f0.y;
              w2 = s * f1.x;
              w3 = s * f1.y;
            } else {
              const std::uint32_t c0 = w16 & 15U;
              const std::uint32_t c1 = (w16 >> 4U) & 15U;
              const std::uint32_t c2 = (w16 >> 8U) & 15U;
              const std::uint32_t c3 = (w16 >> 12U) & 15U;
              const float s = sc[o];
              const float b = bi[o];
              w0 = fmaf(s, static_cast<float>(c0), b);
              w1 = fmaf(s, static_cast<float>(c1), b);
              w2 = fmaf(s, static_cast<float>(c2), b);
              w3 = fmaf(s, static_cast<float>(c3), b);
            }
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                float acc_s = acc[o][t];
                acc_s = fmaf(w0, xv[t].x, acc_s);
                acc_s = fmaf(w1, xv[t].y, acc_s);
                acc_s = fmaf(w2, xv[t].z, acc_s);
                acc_s = fmaf(w3, xv[t].w, acc_s);
                acc[o][t] = acc_s;
              }
            }
          }
        }
      });
    } else {
      run_tiles([&](std::uint32_t seg, std::uint32_t local_seg) {
        Values w[Outs];
#pragma unroll
        for (int o = 0; o < Outs; ++o) D::Load(a.w, row[o], seg, w[o]);
        accumulate(seg, local_seg, w);
      });
    }
  } else {
    // Depth: a lane's next segments' weights loaded before any is summed (the
    // pipelined form's), each row's sums still in k order.
    if constexpr (kCoopX) {
      for (std::uint32_t tile_seg0 = 0; tile_seg0 < segs; tile_seg0 += kTileSegs) {
        if (tile_seg0 > 0U) __syncthreads();
        load_x_tile(tile_seg0);
        if (!active) continue;
        if constexpr (Depth == 2) {
          if (tile_seg0 + 32U + lane < segs) {
            Values w[2][Outs];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
              for (int o = 0; o < Outs; ++o)
                D::Load(a.w, row[o], tile_seg0 + (32U * static_cast<std::uint32_t>(u)) + lane,
                        w[u][o]);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              const std::uint32_t local_seg = (32U * static_cast<std::uint32_t>(u)) + lane;
              accumulate(tile_seg0 + local_seg, local_seg, w[u]);
            }
          } else if (tile_seg0 + lane < segs) {
            Values w[Outs];
#pragma unroll
            for (int o = 0; o < Outs; ++o) D::Load(a.w, row[o], tile_seg0 + lane, w[o]);
            accumulate(tile_seg0 + lane, lane, w);
          }
        } else {
#pragma unroll
          for (int pass = 0; pass < kTilePasses; ++pass) {
            const std::uint32_t local_seg = (static_cast<std::uint32_t>(pass) * 32U) + lane;
            const std::uint32_t s = tile_seg0 + local_seg;
            if (s < segs) {
              Values w[Outs];
#pragma unroll
              for (int o = 0; o < Outs; ++o) D::Load(a.w, row[o], s, w[o]);
              accumulate(s, local_seg, w);
            }
          }
        }
      }
    } else {
      std::uint32_t seg = lane;
      if constexpr (Depth > 1) {
        for (; seg + (32U * (Depth - 1)) < segs; seg += 32U * Depth) {
          Values w[Depth][Outs];
#pragma unroll
          for (int u = 0; u < Depth; ++u) {
#pragma unroll
            for (int o = 0; o < Outs; ++o)
              D::Load(a.w, row[o], seg + (32U * static_cast<std::uint32_t>(u)), w[u][o]);
          }
#pragma unroll
          for (int u = 0; u < Depth; ++u)
            accumulate(seg + (32U * static_cast<std::uint32_t>(u)), 0U, w[u]);
        }
      }
      for (; seg < segs; seg += 32U) {
        Values w[Outs];
#pragma unroll
        for (int o = 0; o < Outs; ++o) D::Load(a.w, row[o], seg, w[o]);
        accumulate(seg, 0U, w);
      }
    }
  }
  DecodePdlLc();
  if constexpr (kCoopX) {
    if (!active) return;
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float scale = PreScaledRowScale<D>::value ? 1.0f : RowScale(a.w, row[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s = WarpSum(acc[o][t]);
        if (lane == 0 && n < a.outputs) {
          float out = PreScaledRowScale<D>::value ? s : __fmul_rn(s, scale);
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

// An expert worklist at decode (Q35-C9): each expert has at most the step's
// few tokens as pairs, where TileKernel's 16-row tile computes one or two
// rows of BF16 inputs and re-stages the weight through shared memory.
// Here a warp computes one output row of one expert (grid y) for up to
// `Cols` of its pairs at a time from one read of the weight's segment, with
// VectorKernel's arithmetic: F32 inputs (each pair's row of x, gathered),
// segments in k order a lane, WarpSum, the row scale. A pair's sums depend
// on its own row only, never on its expert's other pairs.
inline constexpr std::uint32_t kGroupedVecWarps = 8;

template <class D, int Cols, int Outs = 2>
__global__ void __launch_bounds__(kGroupedVecWarps * 32) GroupedVectorKernel(const Args a) {
  const std::uint32_t e = blockIdx.y;
  const std::int32_t lo = __ldg(a.offsets + e);
  const std::int32_t hi = __ldg(a.offsets + e + 1);
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  const std::uint32_t n0 =
      ((blockIdx.x * kGroupedVecWarps) + (threadIdx.x >> 5U)) * static_cast<std::uint32_t>(Outs);
  if (begin >= end || n0 >= a.outputs) {
    return;
  }
  const Operand w = a.experts[e];
  if (w.k != a.w.k || w.rows != a.w.rows) {
    return;  // not an operand of the product's format: its pairs are skipped
  }
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t segs = w.k / kSegment;
  std::uint32_t row[Outs];
  float scale[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    row[o] = a.first + (n < a.outputs ? n : (a.outputs - 1U));
    scale[o] = PreScaledRowScale<D>::value ? 1.0f : RowScale(w, row[o]);
  }
  for (std::uint32_t m0 = begin; m0 < end; m0 += static_cast<std::uint32_t>(Cols)) {
    // Each pair's input row, or none (past the expert's pairs, or a row
    // past x_rows): warp-uniform, so every lane takes the same branches.
    const float* xp[Cols];
    bool live[Cols];
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      const std::uint32_t m = m0 + static_cast<std::uint32_t>(t);
      const std::int32_t pr = m < end ? __ldg(a.pair_rows + m) : -1;
      live[t] = pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows;
      xp[t] = live[t] ? a.x + (static_cast<std::uint64_t>(pr) * a.x_stride) : a.x;
    }
    float acc[Outs][Cols];
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
#pragma unroll
      for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
    }
    for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
      Values v[Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) D::Load(w, row[o], seg, v[o]);
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (live[t]) {
          const auto* x4 = reinterpret_cast<const float4*>(xp[t] + (seg * kSegment));
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 x = __ldg(x4 + q);
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              float s = acc[o][t];
              s = fmaf(v[o][4 * q], x.x, s);
              s = fmaf(v[o][(4 * q) + 1], x.y, s);
              s = fmaf(v[o][(4 * q) + 2], x.z, s);
              s = fmaf(v[o][(4 * q) + 3], x.w, s);
              acc[o][t] = s;
            }
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (!live[t]) continue;
      const std::uint32_t m = m0 + static_cast<std::uint32_t>(t);
      std::uint32_t out = m;
      if (a.pair_out != nullptr) {
        const std::int32_t po = __ldg(a.pair_out + m);
        if (po < 0) continue;
        out = static_cast<std::uint32_t>(po);
      }
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const float s = WarpSum(acc[o][t]);
        const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
        if (lane == 0 && out < a.y_rows && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(out) * a.y_stride) + n] =
              PreScaledRowScale<D>::value ? s : (s * scale[o]);
        }
      }
    }
  }
}

__device__ __forceinline__ float GgmlFastSwiGlu(float g, float u);

__device__ __forceinline__ float GroupedGluEval(const Args& a, float g, float u) {
  if (a.glu == 0U) return GgmlFastSwiGlu(g, u);
  return Glu(a.glu, g, u, a.limit, a.up_limit);
}

constexpr bool SupportedGroupedGlu(std::uint8_t glu) {
  return glu == 0U || glu == 1U || glu == 2U || glu == 3U || glu == 5U;
}

// Fused gate + up + GLU over a resident expert worklist at 1 to 4 decode
// tokens: each warp reads x once per segment for both weights and writes
// GroupedGluEval(a, gate, up), bit-identical to separate GroupedVectorKernel
// launches followed by the GLU.
template <class D, int Cols, int kGluMode = -1>
__global__ void __launch_bounds__(kGroupedVecWarps * 32) GroupedVectorGluKernel(const Args a) {
  const std::uint32_t e = blockIdx.y;
  const std::int32_t lo = __ldg(a.offsets + e);
  const std::int32_t hi = __ldg(a.offsets + e + 1);
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  const std::uint32_t n = (blockIdx.x * kGroupedVecWarps) + (threadIdx.x >> 5U);
  if (begin >= end || n >= a.outputs) {
    return;
  }
  const Operand w = a.experts[e];
  const Operand w2 = a.experts2[e];
  if (w.k != a.w.k || w.rows != a.w.rows || w2.k != a.w2.k || w2.rows != a.w2.rows) {
    return;
  }
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t gate_row = a.first + n;
  const std::uint32_t up_row = a.first2 + n;
  const std::uint32_t segs = w.k / kSegment;
  const float g_scale = PreScaledRowScale<D>::value ? 1.0f : RowScale(w, gate_row);
  const float u_scale = PreScaledRowScale<D>::value ? 1.0f : RowScale(w2, up_row);
  for (std::uint32_t m0 = begin; m0 < end; m0 += static_cast<std::uint32_t>(Cols)) {
    const float* xp[Cols];
    bool live[Cols];
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      const std::uint32_t m = m0 + static_cast<std::uint32_t>(t);
      const std::int32_t pr = m < end ? __ldg(a.pair_rows + m) : -1;
      live[t] = pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows;
      xp[t] = live[t] ? a.x + (static_cast<std::uint64_t>(pr) * a.x_stride) : a.x;
    }
    float g[Cols];
    float u[Cols];
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      g[t] = 0.0f;
      u[t] = 0.0f;
    }
    for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
      Values vg;
      Values vu;
      D::Load(w, gate_row, seg, vg);
      D::Load(w2, up_row, seg, vu);
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (live[t]) {
          const auto* x4 = reinterpret_cast<const float4*>(xp[t] + (seg * kSegment));
          float sg = g[t];
          float su = u[t];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 x = __ldg(x4 + q);
            sg = fmaf(vg[4 * q], x.x, sg);
            sg = fmaf(vg[(4 * q) + 1], x.y, sg);
            sg = fmaf(vg[(4 * q) + 2], x.z, sg);
            sg = fmaf(vg[(4 * q) + 3], x.w, sg);
            su = fmaf(vu[4 * q], x.x, su);
            su = fmaf(vu[(4 * q) + 1], x.y, su);
            su = fmaf(vu[(4 * q) + 2], x.z, su);
            su = fmaf(vu[(4 * q) + 3], x.w, su);
          }
          g[t] = sg;
          u[t] = su;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (!live[t]) continue;
      const float gs = PreScaledRowScale<D>::value ? WarpSum(g[t]) : (WarpSum(g[t]) * g_scale);
      const float us = PreScaledRowScale<D>::value ? WarpSum(u[t]) : (WarpSum(u[t]) * u_scale);
      const std::uint32_t m = m0 + static_cast<std::uint32_t>(t);
      std::uint32_t out = m;
      if (a.pair_out != nullptr) {
        const std::int32_t po = __ldg(a.pair_out + m);
        if (po < 0) continue;
        out = static_cast<std::uint32_t>(po);
      }
      if (lane == 0 && out < a.y_rows) {
        float val;
        if constexpr (kGluMode == 0) {
          val = GgmlFastSwiGlu(gs, us);
        } else if constexpr (kGluMode == 5) {
          val = Glu(5U, gs, us, a.limit, a.up_limit);
        } else {
          val = GroupedGluEval(a, gs, us);
        }
        a.y[(static_cast<std::uint64_t>(out) * a.y_stride) + n] = val;
      }
    }
  }
}

template <class DG, class DU, int Cols>
__global__ void __launch_bounds__(kVectorWarps * 32) VectorGluKernel(const Args a) {
  DecodePdlSync();
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n = (blockIdx.x * kVectorWarps) + (threadIdx.x >> 5U);
  if (n >= a.outputs) {
    DecodePdlLc();
    return;
  }
  const std::uint32_t gate_row = a.first + n;
  const std::uint32_t up_row = a.first2 + n;
  const std::uint32_t segs = a.w.k / kSegment;
  float g[Cols];
  float u[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    g[t] = 0.0f;
    u[t] = 0.0f;
  }
  for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
    Values w;
    DG::Load(a.w, gate_row, seg, w);
    Accumulate<Cols>(a, seg, w, g, a.x);
    DU::Load(a.w2, up_row, seg, w);
    Accumulate<Cols>(a, seg, w, u, a.x2 != nullptr ? a.x2 : a.x);
  }
  DecodePdlLc();
  const float gate_scale = PreScaledRowScale<DG>::value ? 1.0f : RowScale(a.w, gate_row);
  const float up_scale = PreScaledRowScale<DU>::value ? 1.0f : RowScale(a.w2, up_row);
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) < a.rows) {
      const float gs = WarpSum(g[t]);
      const float us = WarpSum(u[t]);
      if (lane == 0) {
        const float gv = PreScaledRowScale<DG>::value ? gs : (gs * gate_scale);
        const float uv = PreScaledRowScale<DU>::value ? us : (us * up_scale);
        a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = Glu(a.glu, gv, uv, a.limit);
      }
    }
  }
}

// Multi-row cooperative-x FP8 GLU vector kernel: computes `Outs` adjacent
// gate+up output pairs per warp in a single weight pass, staging `a.x` in
// shared memory for Cols >= 4 (16 KiB at Cols=4/8, 32 KiB at Cols=16) and
// keeping exact VectorGluKernel fmaf order per (o, t).
template <int Cols, int Outs, int Warps>
__global__ void __launch_bounds__(Warps * 32,
                                  (Cols >= 16) ? 2 : (Warps == 4 ? 4 : (Warps == 2 ? 6 : 2)))
    Fp8VectorGluOutsKernel(const Args a) {
  static_assert(Outs == 2 && Cols > 1);
  static_assert(Warps == 2 || Warps == 4);
  constexpr bool kCoopX = (Cols >= 4);
  constexpr std::uint32_t kTileSegs = (Cols == 4) ? 64U : 32U;
  constexpr std::uint32_t kTileVec4 = kTileSegs * 4U;
  constexpr std::uint32_t kTileVec4Shift = (Cols == 4) ? 8U : 7U;
  constexpr std::uint32_t kTileVec4Mask = kTileVec4 - 1U;
  constexpr int kTilePasses = static_cast<int>(kTileSegs / 32U);
  __shared__ __align__(16) float4 smem_x[kCoopX ? (Cols * kTileVec4) : 1];
  DecodePdlSync();
  if (a.outputs == 0U) {
    DecodePdlLc();
    return;
  }
  const std::uint32_t lane = threadIdx.x & 31U;
  constexpr std::uint32_t warps = static_cast<std::uint32_t>(Warps);
  const std::uint32_t n0 = ((blockIdx.x * warps) + (threadIdx.x >> 5U)) * Outs;
  const bool active = n0 < a.outputs;
  if constexpr (!kCoopX) {
    if (!active) {
      DecodePdlLc();
      return;
    }
  }
  const bool cold = (static_cast<std::uint64_t>(a.outputs) * a.w.k * 2ULL) > kColdWeightBytes;
  const std::uint32_t segs = a.w.k / kSegment;
  const std::uint32_t grid_cols = a.w.k >> 7U;
  const bool pt_g = (a.w.rows_per_scale == a.w.scale_row_bytes && a.w.pad >= a.w.k);
  const bool pt_u = (a.w2.rows_per_scale == a.w2.scale_row_bytes && a.w2.pad >= a.w2.k);

  std::uint32_t row_g[Outs];
  std::uint32_t row_u[Outs];
  const std::uint8_t* wdata_g[Outs];
  const std::uint8_t* wdata_u[Outs];
  const float* wscale_g[Outs];
  const float* wscale_u[Outs];
  float tensor_sg[Outs];
  float tensor_su[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    row_g[o] = a.first + n;
    row_u[o] = a.first2 + n;
    wdata_g[o] = a.w.data + (static_cast<std::uint64_t>(row_g[o]) * a.w.k);
    wdata_u[o] = a.w2.data + (static_cast<std::uint64_t>(row_u[o]) * a.w2.k);
    if (pt_g) {
      const std::uint32_t proj =
          row_g[o] < a.w.rows_per_scale ? 0U : (row_g[o] / a.w.rows_per_scale);
      tensor_sg[o] = __ldg(reinterpret_cast<const float*>(a.w.scales) + proj);
      wscale_g[o] = nullptr;
    } else {
      tensor_sg[o] = 0.0f;
      wscale_g[o] = reinterpret_cast<const float*>(a.w.scales) +
                    (static_cast<std::uint64_t>(row_g[o] >> 7U) * grid_cols);
    }
    if (pt_u) {
      const std::uint32_t proj =
          row_u[o] < a.w2.rows_per_scale ? 0U : (row_u[o] / a.w2.rows_per_scale);
      tensor_su[o] = __ldg(reinterpret_cast<const float*>(a.w2.scales) + proj);
      wscale_u[o] = nullptr;
    } else {
      tensor_su[o] = 0.0f;
      wscale_u[o] = reinterpret_cast<const float*>(a.w2.scales) +
                    (static_cast<std::uint64_t>(row_u[o] >> 7U) * grid_cols);
    }
  }

  float acc_g[Outs][Cols];
  float acc_u[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      acc_g[o][t] = 0.0f;
      acc_u[o][t] = 0.0f;
    }
  }

  const auto load_x_tile = [&](std::uint32_t tile_seg0) {
    if constexpr (kCoopX) {
      const std::uint32_t k0 = tile_seg0 * kSegment;
      const std::uint32_t rem_vec4 = (a.w.k > k0) ? min(kTileVec4, (a.w.k - k0) >> 2U) : 0U;
      constexpr std::uint32_t kTotalVec4 = static_cast<std::uint32_t>(Cols) * kTileVec4;
      constexpr std::uint32_t kThreads = Warps * 32U;
#pragma unroll
      for (std::uint32_t idx = threadIdx.x; idx < kTotalVec4; idx += kThreads) {
        const std::uint32_t t = idx >> kTileVec4Shift;
        const std::uint32_t f4 = idx & kTileVec4Mask;
        if (t < a.rows && f4 < rem_vec4) {
          const auto* src = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + k0);
          smem_x[(t * kTileVec4) + SwizzleX4(f4)] = src[f4];
        }
      }
      __syncthreads();
    }
  };
  const auto read_x4 = [&](int t, std::uint32_t s, std::uint32_t local_seg, int q) -> float4 {
    if constexpr (kCoopX) {
      const std::uint32_t f4 = (local_seg * 4U) + static_cast<std::uint32_t>(q);
      return smem_x[(static_cast<std::uint32_t>(t) * kTileVec4) + SwizzleX4(f4)];
    } else {
      return __ldg(reinterpret_cast<const float4*>(
                       a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (s * kSegment)) +
                   q);
    }
  };

  uint4 cur_g[Outs];
  uint4 cur_u[Outs];
  float cur_sg[Outs];
  float cur_su[Outs];
  if (active && lane < segs) {
    const std::uint32_t init_col_blk = (lane * kSegment) >> 7U;
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* pg = wdata_g[o] + (static_cast<std::uint64_t>(lane) * kSegment);
      const std::uint8_t* pu = wdata_u[o] + (static_cast<std::uint64_t>(lane) * kSegment);
      cur_g[o] = cold ? LoadStream128(pg) : Load16(pg);
      cur_u[o] = cold ? LoadStream128(pu) : Load16(pu);
      cur_sg[o] = pt_g ? tensor_sg[o] : __ldg(wscale_g[o] + init_col_blk);
      cur_su[o] = pt_u ? tensor_su[o] : __ldg(wscale_u[o] + init_col_blk);
    }
  }

  const auto step = [&](std::uint32_t seg, std::uint32_t local_seg) {
    const std::uint32_t next_seg = seg + 32U;
    uint4 nxt_g[Outs];
    uint4 nxt_u[Outs];
    float nxt_sg[Outs];
    float nxt_su[Outs];
    if (next_seg < segs) {
      const std::uint32_t nxt_col_blk = (next_seg * kSegment) >> 7U;
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint8_t* pg = wdata_g[o] + (static_cast<std::uint64_t>(next_seg) * kSegment);
        const std::uint8_t* pu = wdata_u[o] + (static_cast<std::uint64_t>(next_seg) * kSegment);
        nxt_g[o] = cold ? LoadStream128(pg) : Load16(pg);
        nxt_u[o] = cold ? LoadStream128(pu) : Load16(pu);
        nxt_sg[o] = pt_g ? tensor_sg[o] : __ldg(wscale_g[o] + nxt_col_blk);
        nxt_su[o] = pt_u ? tensor_su[o] : __ldg(wscale_u[o] + nxt_col_blk);
      }
    }
    const auto run_q = [&](int q) {
      float wg[Outs][4];
      float wu[Outs][4];
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint32_t word_g =
            q == 0 ? cur_g[o].x : (q == 1 ? cur_g[o].y : (q == 2 ? cur_g[o].z : cur_g[o].w));
        const std::uint32_t word_u =
            q == 0 ? cur_u[o].x : (q == 1 ? cur_u[o].y : (q == 2 ? cur_u[o].z : cur_u[o].w));
        UnpackE4m3x4(word_g, cur_sg[o], wg[o]);
        UnpackE4m3x4(word_u, cur_su[o], wu[o]);
      }
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const float4 xv = read_x4(t, seg, local_seg, q);
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            float sg = acc_g[o][t];
            sg = fmaf(wg[o][0], xv.x, sg);
            sg = fmaf(wg[o][1], xv.y, sg);
            sg = fmaf(wg[o][2], xv.z, sg);
            sg = fmaf(wg[o][3], xv.w, sg);
            acc_g[o][t] = sg;
            float su = acc_u[o][t];
            su = fmaf(wu[o][0], xv.x, su);
            su = fmaf(wu[o][1], xv.y, su);
            su = fmaf(wu[o][2], xv.z, su);
            su = fmaf(wu[o][3], xv.w, su);
            acc_u[o][t] = su;
          }
        }
      }
    };
    if constexpr (Cols >= 8) {
#pragma unroll 1
      for (int q = 0; q < 4; ++q) run_q(q);
    } else {
#pragma unroll
      for (int q = 0; q < 4; ++q) run_q(q);
    }
    if (next_seg < segs) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        cur_g[o] = nxt_g[o];
        cur_u[o] = nxt_u[o];
        cur_sg[o] = nxt_sg[o];
        cur_su[o] = nxt_su[o];
      }
    }
  };

  if constexpr (kCoopX) {
    for (std::uint32_t tile_seg0 = 0; tile_seg0 < segs; tile_seg0 += kTileSegs) {
      if (tile_seg0 > 0U) __syncthreads();
      load_x_tile(tile_seg0);
#pragma unroll
      for (int pass = 0; pass < kTilePasses; ++pass) {
        const std::uint32_t local_seg = (static_cast<std::uint32_t>(pass) * 32U) + lane;
        const std::uint32_t s = tile_seg0 + local_seg;
        if (active && s < segs) {
          step(s, local_seg);
        }
      }
    }
  } else {
    for (std::uint32_t s = lane; s < segs; s += 32U) {
      step(s, 0U);
    }
  }

  DecodePdlLc();
  if constexpr (kCoopX) {
    if (!active) return;
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    if (n >= a.outputs) continue;
    const float gate_scale = RowScale(a.w, a.first + n);
    const float up_scale = RowScale(a.w2, a.first2 + n);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float gs = WarpSum(acc_g[o][t]);
        const float us = WarpSum(acc_u[o][t]);
        if (lane == 0U) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
              Glu(a.glu, gs * gate_scale, us * up_scale, a.limit);
        }
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ T FromFloat(float v);
template <>
__device__ __forceinline__ float FromFloat<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ __half FromFloat<__half>(float v) {
  return __float2half_rn(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 FromFloat<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

// D = A B + C for one m16n8k16 tile: A row-major 16 x 16, B column-major
// 16 x 8, F32 accumulators (PTX ISA's fragment layouts).
template <typename T>
__device__ __forceinline__ void Mma(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                    std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same_v<T, __half>) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
        "{%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
        "{%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
#else
  (void)c;
  (void)a;
  (void)b0;
  (void)b1;
  __trap();  // the host never launches the mma path below sm_80
#endif
}

template <typename T>
__device__ __forceinline__ std::uint32_t Pair(const T* p) {
  return *reinterpret_cast<const std::uint32_t*>(p);
}

// One block's tiles: kGrouped over expert blockIdx.y's pairs, otherwise
// over the input rows of tile blockIdx.y.
template <class D, int BM, bool kMma, bool kGrouped>
__global__ void __launch_bounds__(kTileThreads) TileKernel(const Args a) {
  static_assert(BM == 16 || BM == 64);
  using T = std::conditional_t<kMma, typename D::Mma, float>;
  constexpr int kStride = kTileK + (kMma ? 8 : 1);
  __shared__ __align__(16) T as[BM * kStride];
  __shared__ __align__(16) T bs[kTileN * kStride];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t n0 = blockIdx.x * kTileN;
  Operand w;
  std::uint32_t begin = 0;
  std::uint32_t end = 0;
  if constexpr (kGrouped) {
    const std::uint32_t e = blockIdx.y;
    w = a.experts[e];
    if (w.k != a.w.k || w.rows != a.w.rows) {
      return;  // not an operand of the product's format: its pairs are skipped
    }
    const std::int32_t lo = __ldg(a.offsets + e);
    const std::int32_t hi = __ldg(a.offsets + e + 1);
    begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
    end = hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  } else {
    w = a.w;
    begin = blockIdx.y * BM;
    end = min(begin + BM, a.rows);
  }
  const std::uint32_t segs = w.k / kSegment;

  constexpr int kWarpsM = BM == 16 ? 1 : 2;
  constexpr int kWarpsN = 4 / kWarpsM;
  constexpr int kWm = BM / kWarpsM;
  constexpr int kWn = kTileN / kWarpsN;
  constexpr int kMt = kWm / 16;
  constexpr int kNt = kWn / 8;
  constexpr int kTm = BM / 16;  // the FMA path's rows a thread
  [[maybe_unused]] const std::uint32_t lane = tid & 31U;
  [[maybe_unused]] const std::uint32_t warp = tid >> 5U;
  [[maybe_unused]] const std::uint32_t wm = warp % kWarpsM;
  [[maybe_unused]] const std::uint32_t wn = warp / kWarpsM;
  [[maybe_unused]] const std::uint32_t g = lane >> 2U;
  [[maybe_unused]] const std::uint32_t q = lane & 3U;
  [[maybe_unused]] const std::uint32_t tm = tid % 16U;
  [[maybe_unused]] const std::uint32_t tn = tid / 16U;

  for (std::uint32_t m0 = begin; m0 < end; m0 += BM) {
    float c[kMma ? kMt : kTm][kMma ? kNt : 8][kMma ? 4 : 1];
#pragma unroll
    for (int i = 0; i < (kMma ? kMt : kTm); ++i) {
#pragma unroll
      for (int j = 0; j < (kMma ? kNt : 8); ++j) {
#pragma unroll
        for (int l = 0; l < (kMma ? 4 : 1); ++l) {
          c[i][j][l] = 0.0f;
        }
      }
    }
    for (std::uint32_t k0 = 0; k0 < w.k; k0 += kTileK) {
      // The input tile: BM rows by 32, a float4 at a time.
#pragma unroll
      for (int i = 0; i < BM / 16; ++i) {
        const std::uint32_t idx = tid + (static_cast<std::uint32_t>(i) * kTileThreads);
        const std::uint32_t r = idx / (kTileK / 4);
        const std::uint32_t col = (idx % (kTileK / 4)) * 4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const std::uint32_t m = m0 + r;
        if (m < end && k0 + col < w.k) {
          std::uint32_t xr = m;
          bool ok = true;
          if constexpr (kGrouped) {
            const std::int32_t pr = __ldg(a.pair_rows + m);
            ok = pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows;
            xr = static_cast<std::uint32_t>(pr);
          }
          if (ok) {
            const float* xp = a.x + (static_cast<std::uint64_t>(xr) * a.x_stride);
            v = __ldg(reinterpret_cast<const float4*>(xp + k0 + col));
          }
        }
        T* dst = as + (r * kStride) + col;
        dst[0] = FromFloat<T>(v.x);
        dst[1] = FromFloat<T>(v.y);
        dst[2] = FromFloat<T>(v.z);
        dst[3] = FromFloat<T>(v.w);
      }
      // The weight tile: 64 rows by two segments, a segment a thread.
      {
        const std::uint32_t r = tid / 2;
        const std::uint32_t s = tid % 2;
        const std::uint32_t n = n0 + r;
        const std::uint32_t seg = (k0 / kSegment) + s;
        Values v;
        if (n < a.outputs && seg < segs) {
          D::Load(w, a.first + n, seg, v);
        } else {
#pragma unroll
          for (int i = 0; i < static_cast<int>(kSegment); ++i) {
            v[i] = 0.0f;
          }
        }
        T* dst = bs + (r * kStride) + (s * kSegment);
#pragma unroll
        for (int i = 0; i < static_cast<int>(kSegment); ++i) {
          dst[i] = FromFloat<T>(v[i]);
        }
      }
      __syncthreads();
      if constexpr (kMma) {
#pragma unroll
        for (int kk = 0; kk < kTileK; kk += 16) {
          std::uint32_t af[kMt][4];
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t r0 = (wm * kWm) + (mt * 16) + g;
            const T* p = as + (r0 * kStride) + kk + (q * 2);
            af[mt][0] = Pair(p);
            af[mt][1] = Pair(p + (8 * kStride));
            af[mt][2] = Pair(p + 8);
            af[mt][3] = Pair(p + (8 * kStride) + 8);
          }
#pragma unroll
          for (int nt = 0; nt < kNt; ++nt) {
            const std::uint32_t c0 = (wn * kWn) + (nt * 8) + g;
            const T* p = bs + (c0 * kStride) + kk + (q * 2);
            const std::uint32_t b0 = Pair(p);
            const std::uint32_t b1 = Pair(p + 8);
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
              Mma<T>(c[mt][nt], af[mt], b0, b1);
            }
          }
        }
      } else {
#pragma unroll 4
        for (int k = 0; k < kTileK; ++k) {
          float av[kTm];
          float bv[8];
#pragma unroll
          for (int i = 0; i < kTm; ++i) {
            av[i] = static_cast<float>(as[((tm + (16 * i)) * kStride) + k]);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            bv[j] = static_cast<float>(bs[((tn + (8 * j)) * kStride) + k]);
          }
#pragma unroll
          for (int i = 0; i < kTm; ++i) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              c[i][j][0] = fmaf(av[i], bv[j], c[i][j][0]);
            }
          }
        }
      }
      __syncthreads();
    }

    // Each output once, times its row's tensor scale.
    auto store = [&](std::uint32_t r, std::uint32_t col, float value) {
      const std::uint32_t m = m0 + r;
      const std::uint32_t n = n0 + col;
      if (m >= end || n >= a.outputs) {
        return;
      }
      std::uint32_t out = m;
      if constexpr (kGrouped) {
        if (a.pair_out != nullptr) {
          const std::int32_t po = __ldg(a.pair_out + m);
          if (po < 0) {
            return;
          }
          out = static_cast<std::uint32_t>(po);
        }
        if (out >= a.y_rows) {
          return;
        }
      }
      a.y[(static_cast<std::uint64_t>(out) * a.y_stride) + n] =
          PreScaledRowScale<D>::value ? value : (value * RowScale(w, a.first + n));
    };
    if constexpr (kMma) {
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const std::uint32_t r = (wm * kWm) + (mt * 16) + g;
          const std::uint32_t col = (wn * kWn) + (nt * 8) + (q * 2);
          store(r, col, c[mt][nt][0]);
          store(r, col + 1, c[mt][nt][1]);
          store(r + 8, col, c[mt][nt][2]);
          store(r + 8, col + 1, c[mt][nt][3]);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < kTm; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          store(tm + (16 * i), tn + (8 * j), c[i][j][0]);
        }
      }
    }
  }
}

// Q35PF: the grouped tiles at prefill (more than 16 pairs an expert hinted),
// TileKernel<D, 64, true, true>'s arithmetic bit for bit:
// the same BF16/F16 roundings of the input and of D::Load's values, the same
// m16n8k16 MMAs over k in ascending steps of 16 into F32, the same row scale.
// 128 outputs a block in eight warps (half the input re-reads), 64 pairs a
// tile, an expert's tiles spread over gridDim.z blocks (so a hot expert's pairs
// do not run in one block), fragments by ldmatrix, and the next k-step's input
// and weight loaded into registers while the current one's MMAs run, in two
// shared-memory stages (one barrier a step).
inline constexpr int kPipeN = 128;
inline constexpr int kPipeThreads = 256;

__device__ __forceinline__ void LdMatrix4(std::uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const auto a = static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
#else
  (void)p;
  r[0] = r[1] = r[2] = r[3] = 0;
  __trap();
#endif
}

// Two values rounded as FromFloat<T> rounds each, low half first.
template <typename T>
__device__ __forceinline__ std::uint32_t PackPair(float lo, float hi) {
  const T l = FromFloat<T>(lo);
  const T h = FromFloat<T>(hi);
  return static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(&l)) |
         (static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(&h)) << 16U);
}

// GGML's CUDA SwiGLU of one value pair as its unary.cu compiles it under
// -use_fast_math (ggml_cuda_op_silu_single(g) * u: x / (1 + expf(-x)) * u),
// instruction for instruction: the PTX nvcc emits for that expression with
// -use_fast_math on sm_121 (mul.ftz by -log2(e), ex2.approx.ftz, add.ftz,
// div.approx.ftz, mul.ftz), so a fused epilogue stores the GLU's own values
// (Q35FUSE: the model's dumps equal main's row for row; the unit test bounds
// it against the exact SwiGLU only).
__device__ __forceinline__ float GgmlFastSwiGlu(float g, float u) {
  float t, e, d, s, y;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(s) : "f"(g), "f"(d));
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(s), "f"(u));
  return y;
}

// kGlu (Template::kGroupedGlu, Q35FUSE): each block's 128 weight rows are 64
// gate outputs and the same 64 up outputs (a.experts2, from a.first2),
// interleaved by warp column: of each warp's 32 rows the first 16 are gate
// outputs n0 + 16 wn + [0, 16) and the last 16 the same up outputs, so a
// thread's gate sum c[mt][nt] and up sum c[mt][nt + 2] are one output's.
// Each sum is the product kernel's own (the same rows, k steps and MMA
// order), scaled as its product stores it; the epilogue stores
// GgmlFastSwiGlu of the pair, the separate GLU's value.
template <class D, bool kGlu = false>
__global__ void __launch_bounds__(kPipeThreads) GroupedPipeKernel(const Args a) {
  constexpr int BM = 64;
  using T = typename D::Mma;
  constexpr int kStride = kTileK + 8;  // 80 bytes a row: ldmatrix rows on distinct banks
  __shared__ __align__(16) T as[2][BM * kStride];
  __shared__ __align__(16) T bs[2][kPipeN * kStride];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t n0 = blockIdx.x * (kGlu ? kPipeN / 2 : kPipeN);
  const std::uint32_t e = blockIdx.y;
  const std::int32_t lo = __ldg(a.offsets + e);
  const std::int32_t hi = __ldg(a.offsets + e + 1);
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  if (begin + (blockIdx.z * BM) >= end) {
    return;
  }
  const Operand w = a.experts[e];
  if (w.k != a.w.k || w.rows != a.w.rows) {
    return;  // not an operand of the product's format: its pairs are skipped
  }
  Operand w2{};
  if constexpr (kGlu) {
    w2 = a.experts2[e];
    if (w2.k != a.w2.k || w2.rows != a.w2.rows) return;
  }
  const std::uint32_t segs = w.k / kSegment;
  const std::uint32_t steps = (w.k + kTileK - 1) / kTileK;

  constexpr int kWarpsM = 2;
  constexpr int kWm = BM / kWarpsM;            // 32 or 64
  constexpr int kWn = kPipeN / (8 / kWarpsM);  // 32
  constexpr int kMt = kWm / 16;
  constexpr int kNt = kWn / 8;
  constexpr int kAVec = (BM * kTileK / 4) / kPipeThreads;  // float4 a thread a step
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t wm = warp % kWarpsM;
  const std::uint32_t wn = warp / kWarpsM;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;
  // The weight segment this thread decodes each step: row br, segment bseg.
  const std::uint32_t br = tid / 2;
  const std::uint32_t bseg = tid % 2;
  // kGlu: row br is warp column br / 32's output 16 (br / 32) + br % 16, of
  // the up weight in the column's second half.
  const bool b_up = kGlu && (br & 16U) != 0;
  const std::uint32_t bn = kGlu ? n0 + ((br / 32U) * 16U) + (br & 15U) : n0 + br;
  const bool b_live = bn < a.outputs;
  const std::uint32_t b_row = (b_up ? a.first2 : a.first) + (b_live ? bn : 0U);
  // ldmatrix addresses (elements): A rows lane % 16 at k (lane / 16) * 8 of
  // each 16-row tile; B rows (outputs) lane % 8 + 8 (lane / 16) at k
  // ((lane / 8) % 2) * 8 of each pair of 8-output tiles.
  const std::uint32_t a_ld = ((wm * kWm) + (lane & 15U)) * kStride + ((lane >> 4U) * 8U);
  const std::uint32_t b_ld =
      ((wn * kWn) + (lane & 7U) + ((lane >> 4U) * 8U)) * kStride + (((lane >> 3U) & 1U) * 8U);

  for (std::uint32_t m0 = begin + (blockIdx.z * BM); m0 < end; m0 += gridDim.z * BM) {
    // This tile's input rows a thread loads: fixed over k.
    const float* xrow[kAVec];
    std::uint32_t acol[kAVec];
    std::uint32_t arow[kAVec];
#pragma unroll
    for (int i = 0; i < kAVec; ++i) {
      const std::uint32_t idx = tid + (static_cast<std::uint32_t>(i) * kPipeThreads);
      arow[i] = idx / (kTileK / 4);
      acol[i] = (idx % (kTileK / 4)) * 4;
      xrow[i] = nullptr;
      const std::uint32_t m = m0 + arow[i];
      if (m < end) {
        const std::int32_t pr = __ldg(a.pair_rows + m);
        if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
          xrow[i] = a.x + (static_cast<std::uint64_t>(pr) * a.x_stride);
        }
      }
    }
    float4 av[kAVec];
    Values bv;
    auto load = [&](std::uint32_t k0) {
#pragma unroll
      for (int i = 0; i < kAVec; ++i) {
        av[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (xrow[i] != nullptr && k0 + acol[i] < w.k) {
          av[i] = __ldg(reinterpret_cast<const float4*>(xrow[i] + k0 + acol[i]));
        }
      }
      const std::uint32_t seg = (k0 / kSegment) + bseg;
      if (b_live && seg < segs) {
        D::Load(b_up ? w2 : w, b_row, seg, bv);
      } else {
#pragma unroll
        for (int i = 0; i < static_cast<int>(kSegment); ++i) bv[i] = 0.0f;
      }
    };
    // Each value rounded as TileKernel rounds it (FromFloat), stored packed:
    // a row's 4 input values as 8 bytes, a segment's 16 weight values as 32.
    auto store = [&](int stage) {
#pragma unroll
      for (int i = 0; i < kAVec; ++i) {
        *reinterpret_cast<uint2*>(as[stage] + (arow[i] * kStride) + acol[i]) =
            make_uint2(PackPair<T>(av[i].x, av[i].y), PackPair<T>(av[i].z, av[i].w));
      }
      auto* dst = reinterpret_cast<uint4*>(bs[stage] + (br * kStride) + (bseg * kSegment));
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        dst[h] = make_uint4(PackPair<T>(bv[(8 * h) + 0], bv[(8 * h) + 1]),
                            PackPair<T>(bv[(8 * h) + 2], bv[(8 * h) + 3]),
                            PackPair<T>(bv[(8 * h) + 4], bv[(8 * h) + 5]),
                            PackPair<T>(bv[(8 * h) + 6], bv[(8 * h) + 7]));
      }
    };
    float c[kMt][kNt][4];
#pragma unroll
    for (int i = 0; i < kMt; ++i)
#pragma unroll
      for (int j = 0; j < kNt; ++j)
#pragma unroll
        for (int l = 0; l < 4; ++l) c[i][j][l] = 0.0f;
    load(0);
    store(0);
    __syncthreads();
    for (std::uint32_t st = 0; st < steps; ++st) {
      const int cur = static_cast<int>(st & 1U);
      if (st + 1 < steps) load((st + 1) * kTileK);
#pragma unroll
      for (int kk = 0; kk < kTileK; kk += 16) {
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
            Mma<T>(c[mt][2 * np], af[mt], bf[0], bf[1]);
            Mma<T>(c[mt][(2 * np) + 1], af[mt], bf[2], bf[3]);
          }
        }
      }
      if (st + 1 < steps) store(cur ^ 1);
      __syncthreads();
    }
    auto put = [&](std::uint32_t r, std::uint32_t col, float value) {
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
      a.y[(static_cast<std::uint64_t>(out) * a.y_stride) + n] =
          PreScaledRowScale<D>::value ? value : (value * RowScale(w, a.first + n));
    };
    // kGlu: output n's gate sum gs and up sum us, each scaled as its product
    // stores it, then the GLU.
    auto put_glu = [&](std::uint32_t r, std::uint32_t col, float gs, float us) {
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
      const float gv = PreScaledRowScale<D>::value ? gs : (gs * RowScale(w, a.first + n));
      const float uv = PreScaledRowScale<D>::value ? us : (us * RowScale(w2, a.first2 + n));
      a.y[(static_cast<std::uint64_t>(out) * a.y_stride) + n] = GroupedGluEval(a, gv, uv);
    };
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      if constexpr (kGlu) {
#pragma unroll
        for (int nt = 0; nt < kNt / 2; ++nt) {
          const std::uint32_t r = (wm * kWm) + (mt * 16) + g;
          const std::uint32_t col = (wn * (kWn / 2)) + (nt * 8) + (q * 2);
          const auto& cg = c[mt][nt];
          const auto& cu = c[mt][nt + (kNt / 2)];
          put_glu(r, col, cg[0], cu[0]);
          put_glu(r, col + 1, cg[1], cu[1]);
          put_glu(r + 8, col, cg[2], cu[2]);
          put_glu(r + 8, col + 1, cg[3], cu[3]);
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const std::uint32_t r = (wm * kWm) + (mt * 16) + g;
          const std::uint32_t col = (wn * kWn) + (nt * 8) + (q * 2);
          put(r, col, c[mt][nt][0]);
          put(r, col + 1, c[mt][nt][1]);
          put(r + 8, col, c[mt][nt][2]);
          put(r + 8, col + 1, c[mt][nt][3]);
        }
      }
    }
  }
}

template <class D>
__global__ void __launch_bounds__(128) RowsKernel(const Args a) {
  const std::uint32_t i = blockIdx.x;
  const std::int32_t id = __ldg(a.ids + i);
  float* out = a.y + (static_cast<std::uint64_t>(i) * a.y_stride);
  const std::uint32_t segs = a.w.k / kSegment;
  if (id < 0 || static_cast<std::uint32_t>(id) >= a.w.rows) {
    for (std::uint32_t j = threadIdx.x; j < a.w.k; j += blockDim.x) {
      out[j] = 0.0f;
    }
    if (threadIdx.x == 0 && a.bad != nullptr) {
      *a.bad = 1;
    }
    return;
  }
  const auto row = static_cast<std::uint32_t>(id);
  const float scale = PreScaledRowScale<D>::value ? 1.0f : RowScale(a.w, row);
  for (std::uint32_t seg = threadIdx.x; seg < segs; seg += blockDim.x) {
    Values v;
    D::Load(a.w, row, seg, v);
#pragma unroll
    for (int j = 0; j < static_cast<int>(kSegment); ++j) {
      // A permuted row's stored value j is its column order[j] (an entry
      // past K is dropped: never a write outside the row).
      const std::uint32_t at = PermutedInput<D>::value
                                   ? __ldg(a.w.input_order + (seg * kSegment) + j)
                                   : (seg * kSegment) + j;
      if (!PermutedInput<D>::value || at < a.w.k) {
        out[at] = PreScaledRowScale<D>::value ? v[j] : (v[j] * scale);
      }
    }
  }
}

// ---------------------------------------------------------------- launchers

inline Status Launched(const char* what) {
  const cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess) {
    return std::unexpected(std::string(what) + ": " + cudaGetErrorString(error));
  }
  return {};
}

inline unsigned Blocks(std::uint32_t count, std::uint32_t per) { return (count + per - 1) / per; }

template <typename KernelFn, typename... KernelArgs>
Status LaunchWithPdl(KernelFn fn, dim3 grid, dim3 block, std::size_t smem, cudaStream_t s,
                     const char* what, const KernelArgs&... args) {
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(__MUSACC__)
  int device = -1;
  bool pdl = false;
  if (cudaGetDevice(&device) == cudaSuccess && device >= 0 && device < 64) {
    static std::atomic<int> cache[64] = {};
    const int cached = cache[device].load(std::memory_order_relaxed);
    if (cached != 0) {
      pdl = cached == 2;
    } else {
      cudaFuncAttributes attr{};
      pdl = ::llmp::kernels::device::SupportsPdl(device) &&
            cudaFuncGetAttributes(&attr, fn) == cudaSuccess && attr.binaryVersion >= 90 &&
            attr.ptxVersion >= 90;
      cache[device].store(pdl ? 2 : 1, std::memory_order_relaxed);
    }
  }
  if (pdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem;
    config.stream = s;
    config.attrs = &attr;
    config.numAttrs = 1;
    const cudaError_t launched = cudaLaunchKernelEx(&config, fn, args...);
    if (launched != cudaSuccess) {
      return std::unexpected(std::string(what) + " launch: " + cudaGetErrorString(launched));
    }
    return Launched(what);
  }
#endif
  fn<<<grid, block, smem, s>>>(args...);
  return Launched(what);
}

template <typename KernelFn>
Status LaunchWithPdl(KernelFn fn, dim3 grid, dim3 block, std::size_t smem, cudaStream_t s,
                     const Args& a, const char* what) {
  return LaunchWithPdl(fn, grid, block, smem, s, what, a);
}

template <class D, int Cols, class Schedule, bool Pipelined>
Status LaunchVectorForm(const Args& a, Stream stream) {
  const dim3 grid(Blocks(a.outputs, kVectorWarps));
  const dim3 block(kVectorWarps * 32);
  auto* s = static_cast<cudaStream_t>(stream);
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(__MUSACC__)
  if constexpr (Schedule::kProgrammatic) {
    static_assert(std::is_same_v<D, Q8_0Blocks>);
    return LaunchWithPdl(VectorKernel<D, Cols, Schedule, Pipelined>, grid, block, 0, s, a,
                         "llmp.decode.vector.pdl");
  }
#endif
  return LaunchWithPdl(VectorKernel<D, Cols, OrdinaryVectorSchedule, Pipelined>, grid, block, 0, s,
                       a, "llmp.decode.vector");
}

// VectorOutsKernel's form (output rows a warp, depth) for a decoder at `Cols`
// input rows and K, or {1, 0}: VectorKernel's. The Q35-C4 screen (Qwen3.8
// 27B's products on a GB10, llmp_decode_templates --case nvfp4_dense and
// fp8_scaled with a screening build, docs/experiments/m35-q35c4/README.md):
// each cell the fastest form, taken where it ran at least 1.05 times the
// incumbent (the pipelined VectorKernel from K 8,192). Only the measured
// cells take it: exactly 2 or 4 input rows (3 rows, through Cols 4, was not
// screened), at least kVectorOutsMinBlocks blocks (the narrowest screened
// winner had 160: N 5,120 at 4 rows a warp) and on sm_121 (the GB10);
// unmeasured decoders and devices keep VectorKernel. Q35-C9 added GGML's
// block_nvfp4 (docs/experiments/m35-q35c9/README.md).
struct VectorOutsForm {
  int outs = 1;
  int depth = 0;
};
inline constexpr std::uint32_t kVectorOutsMinBlocks = 160;
inline constexpr std::uint32_t kVectorOutsMinBlocksCols4 = 128;
template <class D>
constexpr VectorOutsForm VectorOutsOf(int cols, bool long_k) {
  if constexpr (std::is_same_v<D, Nvfp4Split>) {
    if (cols == 2) return {2, 2};
    if (cols == 4) return long_k ? VectorOutsForm{2, 2} : VectorOutsForm{2, 1};
  } else if constexpr (std::is_same_v<D, Fp8ScaledSplit>) {
    if (cols == 2 || cols == 4) return {2, 1};
    if (cols == 8) return {4, 1};
  } else if constexpr (std::is_same_v<D, Mxfp8Split> || std::is_same_v<D, Mxfp8Atoms>) {
    if (cols == 2 || cols == 4) {
      return {4, 1};
    }
  } else if constexpr (std::is_same_v<D, Nvfp4GgmlBlocks>) {
    // Q35-C9 (GGUF NVFP4, Qwen3.5-4B's and Qwen3.8 27B's shapes): 4 rows
    // 1.36-1.61x short, 1.47-1.79x long; 2 rows had no 1.05x form.
    if (cols == 4) return long_k ? VectorOutsForm{4, 2} : VectorOutsForm{4, 1};
  } else if constexpr (std::is_same_v<D, AffineSplit>) {
    if ((cols == 2 || cols == 4) && !long_k) return {4, 1};
  } else if constexpr (std::is_same_v<D, Q8_0Blocks>) {
    if (cols == 4) return {4, 1};
  }
  return {};
}

// The current device's shared bytes a block without an opt-in (cached per
// device; a failed query gives 0, so nothing is staged).
inline std::uint64_t BlockSharedBytes() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return 0;
  static std::atomic<std::int64_t> bytes[64] = {};  // 0 unknown, -1 failed
  if (bytes[device].load(std::memory_order_relaxed) == 0) {
    int b = 0;
    bytes[device] =
        cudaDeviceGetAttribute(&b, cudaDevAttrMaxSharedMemoryPerBlock, device) == cudaSuccess &&
                b > 0
            ? b
            : -1;
  }
  const std::int64_t b = bytes[device].load(std::memory_order_relaxed);
  return b > 0 ? static_cast<std::uint64_t>(b) : 0U;
}

// Whether the current device supports VectorOuts multi-row cooperative-x
// kernels (sm_80+ / kF16Mma capability and at least 48 KiB default shared
// memory per block; cached per device).
inline bool VectorOutsDevice() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return false;
  static std::atomic<int> supported[64] = {};  // 0 unknown, 1 yes, -1 no
  int v = supported[device].load(std::memory_order_relaxed);
  if (v == 0) {
    const bool ok = ::llmp::kernels::device::HasFeatures(device, execution::kF16Mma) &&
                    BlockSharedBytes() >= (48ULL << 10U);
    v = ok ? 1 : -1;
    supported[device].store(v, std::memory_order_relaxed);
  }
  return v > 0;
}

template <class D, int Cols>
constexpr std::uint32_t VectorOutsWarps(std::uint32_t outputs) {
  if constexpr (Cols >= 8 && std::is_same_v<D, Fp8ScaledSplit>) {
    return 4U;
  } else if constexpr (Cols == 4 || std::is_same_v<D, AffineSplit> ||
                       std::is_same_v<D, Mxfp8Split> || std::is_same_v<D, Mxfp8Atoms> ||
                       std::is_same_v<D, Fp8ScaledSplit> || std::is_same_v<D, Nvfp4Split>) {
    // Narrow matrices (e.g. N=256..2048 at Outs=2..4) underfill 48 SMs at 8
    // warps/block (16..64 blocks -> wave-tail imbalance). 2 warps/block for
    // N <= 2048 and 4 warps/block above keep 32..512+ blocks with full
    // warp-level occupancy.
    return outputs <= 2048U ? 2U : 4U;
  }
  return kVectorWarps;
}

template <class D, int Cols, int Outs, int Depth>
Status LaunchVectorOuts(const Args& a, Stream stream) {
  auto* const s = static_cast<cudaStream_t>(stream);
  if constexpr (std::is_same_v<D, Fp8ScaledSplit> && Depth == 1 && (Cols == 2 || Cols == 4) &&
                Outs == 2) {
    if (a.w.rows_per_scale == a.w.scale_row_bytes && a.w.pad >= a.w.k) {
      if (VectorOutsWarps<D, Cols>(a.outputs) == 2U) {
        return LaunchWithPdl(Fp8PerTensorSplitOutsKernel<Cols, Outs, 2>,
                             dim3(Blocks(a.outputs, 2U * Outs)), dim3(2U * 32U), 0, s, a,
                             "llmp.decode.fp8_per_tensor_split_outs");
      }
      return LaunchWithPdl(Fp8PerTensorSplitOutsKernel<Cols, Outs, 4>,
                           dim3(Blocks(a.outputs, 4U * Outs)), dim3(4U * 32U), 0, s, a,
                           "llmp.decode.fp8_per_tensor_split_outs");
    }
  }
  if constexpr (Cols >= 8 && std::is_same_v<D, Fp8ScaledSplit>) {
    return LaunchWithPdl(VectorOutsKernel<D, Cols, Outs, Depth, 4>,
                         dim3(Blocks(a.outputs, 4U * Outs)), dim3(4U * 32U), 0, s, a,
                         "llmp.decode.vector_outs");
  } else if constexpr (Cols == 4 || std::is_same_v<D, AffineSplit> ||
                       std::is_same_v<D, Mxfp8Split> || std::is_same_v<D, Mxfp8Atoms> ||
                       std::is_same_v<D, Fp8ScaledSplit> || std::is_same_v<D, Nvfp4Split>) {
    if (VectorOutsWarps<D, Cols>(a.outputs) == 2U) {
      return LaunchWithPdl(VectorOutsKernel<D, Cols, Outs, Depth, 2>,
                           dim3(Blocks(a.outputs, 2U * Outs)), dim3(2U * 32U), 0, s, a,
                           "llmp.decode.vector_outs");
    }
    return LaunchWithPdl(VectorOutsKernel<D, Cols, Outs, Depth, 4>,
                         dim3(Blocks(a.outputs, 4U * Outs)), dim3(4U * 32U), 0, s, a,
                         "llmp.decode.vector_outs");
  } else {
    return LaunchWithPdl(VectorOutsKernel<D, Cols, Outs, Depth, kVectorWarps>,
                         dim3(Blocks(a.outputs, kVectorWarps * Outs)), dim3(kVectorWarps * 32U), 0,
                         s, a, "llmp.decode.vector_outs");
  }
}

// Whether a product over scale atoms can take the staged form (the atom
// rows whole, the scales' lines aligned, the staged bytes within the
// default shared memory): `regions` 2 for a GLU's two weights.
template <class D = Nvfp4Atoms>
inline bool StagedAtomsFit(const Args& a, int span, int regions, bool staged = true,
                           bool allow_padded = false) {
  constexpr std::uint32_t kScaleBlock = StagedAtomsTraits<D>::kScaleBlock;
  const auto aligned = [](const Operand& p) {
    return (reinterpret_cast<std::uintptr_t>(p.scales) % 16U) == 0 &&
           p.k % (kScaleBlock * kAtomBlocks) == 0;
  };
  const bool pad_ok =
      allow_padded && std::is_same_v<D, Nvfp4Atoms> && regions == 1 && (a.outputs % 32U) == 0U;
  return a.outputs > 0 && (a.outputs % kStagedRows == 0 || pad_ok) && a.first % kStagedRows == 0 &&
         aligned(a.w) && (!staged || StagedBytes<D>(a.w.k, span, regions) <= BlockSharedBytes()) &&
         (regions == 1 || (a.first2 % kStagedRows == 0 && a.w2.k == a.w.k && aligned(a.w2)));
}

// F7f screens (diagnostic A/B only): LLMP_DIAGNOSTIC_ATOM_OUTS forces the
// atoms' vector form ("u" unstaged; "1", "2" or "4" staged output rows a warp),
// LLMP_DIAGNOSTIC_ATOM_DEPTH the staged code depth (1, 2, 4 or 8). Unset (or
// another value): the policy below.
inline int AtomDiagnostic(const char* name) {
  const char* v = std::getenv(name);
  if (v == nullptr) return -1;
  const std::string_view f(v);
  return f == "u" ? 0 : f == "1" ? 1 : f == "2" ? 2 : f == "4" ? 4 : f == "8" ? 8 : -1;
}
inline int AtomOutsDiagnostic() {
  static const int form = AtomDiagnostic("LLMP_DIAGNOSTIC_ATOM_OUTS");
  return form;
}
// LLMP_DIAGNOSTIC_ATOM_SCALES=g: the atom forms read their scales from
// global memory (no staging); s: staged in shared memory.
inline bool AtomScalesGlobal() {
  static const bool global = [] {
    const char* v = std::getenv("LLMP_DIAGNOSTIC_ATOM_SCALES");
    return v != nullptr && std::string_view(v) == "g";
  }();
  return global;
}
// LLMP_DIAGNOSTIC_ATOM_PAD: dynamic shared bytes a block of the global
// form (bounds resident blocks an SM; screens only, at most the
// device's default shared bytes a block).
inline std::size_t AtomPadDiagnostic() {
  static const std::size_t pad = [] {
    const char* v = std::getenv("LLMP_DIAGNOSTIC_ATOM_PAD");
    const long n = v == nullptr ? 0 : std::strtol(v, nullptr, 10);
    return static_cast<std::size_t>(
        n > 0 && static_cast<std::uint64_t>(n) <= BlockSharedBytes() ? n : 0);
  }();
  return pad;
}
inline int AtomDepthDiagnostic() {
  static const int depth = AtomDiagnostic("LLMP_DIAGNOSTIC_ATOM_DEPTH");
  return depth;
}

// The staged form's output rows a warp at `cols` input rows and K, the
// widest a product fits (LaunchAtomsVector halves it while the staged
// bytes exceed the default shared memory). A block's Span = 2 · Outs
// consecutive base rows read 16 · Span contiguous bytes of every atom (32
// at one output row a warp, 128 at four): with the scales streaming cold
// from DRAM, as a model step reads them, the line's width is what the
// layout costs or saves (round 6 in
// docs/experiments/m35-f7f-llama4-nvfp4-atoms, forced forms in the steps
// under nsys, us a launch). Llama 3.3 70B one row: gate/up K8192 N28672
// 591.6 at Span 2, 571.7 at 4, 565.7 at 8 against main's split 568.0; down
// K28672 N8192 602.1 at Span 2, 578.1 at 4 (Span 8 past the default shared
// bytes); k/v K8192 N1024 (32 blocks at Span 8) 24.9 / 25.4 / 25.1 against
// 25.7. Scout two rows: gate/up K5120 N8192 112.4 at Span 4, 110.0 at 8
// (main 109.8); down K8192 N5120 114.8 / 109.2; k/v K5120 N1024 21.7 at
// Span 2 (the one-wave fallback of round 5), 18.5 at Span 8 (main 19.1), so
// no grid minimum narrows the form. At one to four input rows, four
// (round 7's cold screen at four rows: four output rows a warp 0.96-2.26x
// the split vector where Span 8 fits, below 1.0 only on three K 5,120-6,144
// cells within the split's own range; two 0.86-1.05x, one 0.51-0.68x; round
// 5's warm screen had read the two-row form as better from K 8,192). Three
// input rows take the four-row forms too (the padded row re-reads row 0;
// a lone output row a warp at three rows measured 0.55-0.81x cold, the
// unstaged decoder 0.96x). Eight and sixteen input rows (a D-092 verify of
// a declared weight; the GEMM takes these rows otherwise) take four too:
// the split VectorKernel has no several-output form there and re-reads the
// input for every output row, so four output rows a warp measured 2.1-3.0x
// it cold (two, where Span 8 does not fit, 1.4-1.9x; one 0.92-1.03x; the
// unstaged decoder 0.98-0.99x). 0 keeps Nvfp4Atoms' VectorKernel. The same
// forms serve a GLU over two atom weights (LaunchAtomsGlu; before round 7
// it staged one output row a warp, Span 2, which cost 5% cold at K 28,672).
constexpr int StagedAtomsOuts(int cols, std::uint32_t k) {
  (void)k;
  return cols <= 16 ? 4 : 0;
}
inline constexpr int kStagedDepth = 2;
// Below this many blocks (one wave or so) the staged form fetches one
// segment ahead: at depth 2 the one-wave N 1,024 products measured 0.90x
// the split vector, at depth 1 0.95x (round 5, rows 1).
inline constexpr std::uint32_t kStagedDepth1Blocks = 160;
inline constexpr std::uint32_t kStagedGluMaxRows = 4;

template <class D, int Cols, int Outs, int Regions, int Depth>
Status LaunchStagedAtoms(const Args& a, Stream stream) {
  constexpr int kSpan = 2 * Outs;
  const dim3 grid((a.outputs / kStagedRows) * (32U / kSpan));
  const dim3 block(kVectorWarps * 32);
  auto* s = static_cast<cudaStream_t>(stream);
  const char* const what = Regions == 2
                               ? "llmp.decode.vector_glu"
                               : (Outs == 1 ? "llmp.decode.vector" : "llmp.decode.vector_outs");
  if (AtomScalesGlobal()) {
    return LaunchWithPdl(StagedAtomsKernel<D, kSpan, Cols, Outs, Regions, Depth, false>, grid,
                         block, AtomPadDiagnostic(), s, a, what);
  }
  const std::uint64_t scale_bytes = StagedBytes<D>(a.w.k, kSpan, Regions);
  if constexpr (Cols == 4 && Depth <= 2) {
    if ((Regions == 1 || a.x2 == nullptr || a.x2 == a.x) &&
        (scale_bytes + kCoopXBytes) <= BlockSharedBytes()) {
      return LaunchWithPdl(StagedAtomsKernel<D, kSpan, Cols, Outs, Regions, Depth, true, true>,
                           grid, block, static_cast<std::size_t>(scale_bytes + kCoopXBytes), s, a,
                           what);
    }
  }
  return LaunchWithPdl(StagedAtomsKernel<D, kSpan, Cols, Outs, Regions, Depth, true, false>, grid,
                       block, static_cast<std::size_t>(scale_bytes), s, a, what);
}
template <class D, int Cols, int Outs, int Regions>
Status LaunchStagedAtomsDepth(const Args& a, Stream stream) {
  switch (AtomDepthDiagnostic()) {
    case 1:
      return LaunchStagedAtoms<D, Cols, Outs, Regions, 1>(a, stream);
    case 2:
      return LaunchStagedAtoms<D, Cols, Outs, Regions, 2>(a, stream);
    case 8:
      return LaunchStagedAtoms<D, Cols, Outs, Regions, 8>(a, stream);
    case 4:
      return LaunchStagedAtoms<D, Cols, Outs, Regions, 4>(a, stream);
    default:
      break;
  }
  // The screened depth (F7f round 4, docs/experiments/m35-f7f-llama4-nvfp4-atoms):
  // kStagedDepth on the GB10 and at one input row elsewhere; one segment at
  // several input rows off the GB10 (the sm_86 screen's best there).
  const bool one_wave = (a.outputs / kStagedRows) * (32U / (2U * Outs)) < kStagedDepth1Blocks;
  if (!one_wave && (Cols == 1 || VectorOutsDevice()))
    return LaunchStagedAtoms<D, Cols, Outs, Regions, kStagedDepth>(a, stream);
  return LaunchStagedAtoms<D, Cols, Outs, Regions, 1>(a, stream);
}

// The staged form of a product (Regions 1) or GLU (2) over atoms at Cols
// input rows, or nothing when none fits: the policy's output rows a warp
// (StagedAtomsOuts; the rows past a.rows re-read row 0, so the form is the
// same at every row count a Cols serves), narrowed while the staged bytes
// exceed the default shared memory; a forced form (LLMP_DIAGNOSTIC_ATOM_OUTS)
// falls through to the unstaged decoder instead of narrowing. Two narrowed
// forms measured below the unstaged decoder cold (round 7, K 28,672, the
// one K where Span 8 exceeds the default shared memory) and take it instead:
// a GLU at one or two rows narrowed to one output row a warp (Span 2 with
// two regions: 0.95-0.97x the split GLU, unstaged 1.02x) and a four-row
// product narrowed to two (0.89-0.94x the split vector at three and four
// rows, unstaged 0.96-0.98x; at eight and sixteen rows the same narrowed
// form wins 1.4-1.9x and stays).
template <class D, int Cols, int Regions>
std::optional<Status> LaunchStagedAtomsForm(const Args& a, Stream stream) {
  const int forced = AtomOutsDiagnostic();
  int outs = forced >= 0 ? forced : StagedAtomsOuts(Cols, a.w.k);
  if (forced < 0) {
    while (outs > 1 && !StagedAtomsFit<D>(a, 2 * outs, Regions)) outs /= 2;
    if (Regions == 2 && Cols <= 2 && outs == 1) return std::nullopt;
    if (Regions == 1 && Cols == 4 && outs == 2) return std::nullopt;
  }
  if (outs <= 0 || a.rows == 0 || !StagedAtomsFit<D>(a, 2 * outs, Regions)) return std::nullopt;
  if (outs == 4) return LaunchStagedAtomsDepth<D, Cols, 4, Regions>(a, stream);
  if (outs == 2) return LaunchStagedAtomsDepth<D, Cols, 2, Regions>(a, stream);
  return LaunchStagedAtomsDepth<D, Cols, 1, Regions>(a, stream);
}

template <class D, int Cols>
std::optional<Status> LaunchAtomsVector(const Args& a, Stream stream) {
  return LaunchStagedAtomsForm<D, Cols, 1>(a, stream);
}

// A GLU over two atom weights, staged at one to four rows.
template <class D>
inline std::optional<Status> LaunchAtomsGlu(const Args& a, Stream stream) {
  if (a.rows == 0 || a.rows > kStagedGluMaxRows) return std::nullopt;
  if (a.rows <= 1) return LaunchStagedAtomsForm<D, 1, 2>(a, stream);
  if (a.rows <= 2) return LaunchStagedAtomsForm<D, 2, 2>(a, stream);
  return LaunchStagedAtomsForm<D, 4, 2>(a, stream);
}

template <class D, int Cols, class Schedule>
Status LaunchVectorColumns(const Args& a, Stream stream) {
  if constexpr ((std::is_same_v<D, Nvfp4Atoms> || std::is_same_v<D, Mxfp8Atoms>) &&
                !Schedule::kProgrammatic) {
    if (auto staged = LaunchAtomsVector<D, Cols>(a, stream)) return *staged;
  }
  if constexpr ((!Schedule::kProgrammatic || std::is_same_v<D, Q8_0Blocks>) &&
                (Cols == 2 || Cols == 4 || (std::is_same_v<D, Fp8ScaledSplit> && Cols == 8))) {
    constexpr VectorOutsForm kShort = VectorOutsOf<D>(Cols, false);
    constexpr VectorOutsForm kLong = VectorOutsOf<D>(Cols, true);
    constexpr std::uint32_t kMinBlocks =
        (std::is_same_v<D, AffineSplit> || std::is_same_v<D, Q8_0Blocks> ||
         std::is_same_v<D, Mxfp8Split> || std::is_same_v<D, Mxfp8Atoms> ||
         std::is_same_v<D, Fp8ScaledSplit>)
            ? 32U
        : Cols == 4 ? kVectorOutsMinBlocksCols4
                    : kVectorOutsMinBlocks;
    const auto wide = [&](int outs) {
      if constexpr (std::is_same_v<D, AffineSplit>) {
        if (a.w.bits != 4U) return false;
      }
      const std::uint32_t warps = VectorOutsWarps<D, Cols>(a.outputs);
      const bool row_match =
          std::is_same_v<D, Fp8ScaledSplit>
              ? (a.rows <= static_cast<std::uint32_t>(Cols))
              : ((std::is_same_v<D, Q8_0Blocks> || std::is_same_v<D, Mxfp8Split> ||
                  std::is_same_v<D, Mxfp8Atoms>) &&
                         Cols == 4
                     ? (a.rows == 3U || a.rows == 4U)
                     : (a.rows == static_cast<std::uint32_t>(Cols)));
      return row_match &&
             Blocks(a.outputs, warps * static_cast<std::uint32_t>(outs)) >= kMinBlocks &&
             VectorOutsDevice();
    };
    if (a.w.k >= kPipelinedVectorK) {
      if constexpr (kLong.outs > 1) {
        if (wide(kLong.outs)) return LaunchVectorOuts<D, Cols, kLong.outs, kLong.depth>(a, stream);
      }
    } else {
      if constexpr (std::is_same_v<D, AffineSplit>) {
        if (a.w.bits == 4U && a.rows == static_cast<std::uint32_t>(Cols) && VectorOutsDevice()) {
          if (a.outputs <= 256U && a.outputs >= 64U)
            return LaunchVectorOuts<D, Cols, 1, 1>(a, stream);
          if (a.outputs <= 512U && a.outputs > 256U)
            return LaunchVectorOuts<D, Cols, 2, 1>(a, stream);
        }
      }
      if constexpr (kShort.outs > 1) {
        if (wide(kShort.outs))
          return LaunchVectorOuts<D, Cols, kShort.outs, kShort.depth>(a, stream);
      }
    }
  }
  // Four rows at most: at eight the pipelined form measured slower (the
  // S1 bench, prereg-d3ai-vector-bench.json).
  if constexpr (Cols <= 4) {
    if (a.w.k >= kPipelinedVectorK) return LaunchVectorForm<D, Cols, Schedule, true>(a, stream);
  }
  return LaunchVectorForm<D, Cols, Schedule, false>(a, stream);
}

template <class D, class Schedule = OrdinaryVectorSchedule>
Status LaunchVector(const Args& a, Stream stream) {
  if (a.rows <= 1) return LaunchVectorColumns<D, 1, Schedule>(a, stream);
  if (a.rows <= 2) return LaunchVectorColumns<D, 2, Schedule>(a, stream);
  if (a.rows <= 4) return LaunchVectorColumns<D, 4, Schedule>(a, stream);
  if (a.rows <= 8) return LaunchVectorColumns<D, 8, Schedule>(a, stream);
  return LaunchVectorColumns<D, 16, Schedule>(a, stream);
}

template <int Cols>
Status LaunchFp8VectorGluOutsCols(const Args& a, cudaStream_t s) {
  constexpr std::uint32_t kOuts = 2U;
  return LaunchWithPdl(Fp8VectorGluOutsKernel<Cols, kOuts, 4>, dim3(Blocks(a.outputs, 4U * kOuts)),
                       dim3(4U * 32U), 0, s, a, "llmp.decode.vector_glu");
}

template <class DG, class DU>
Status LaunchVectorGlu(const Args& a, Stream stream) {
  const dim3 grid(Blocks(a.outputs, kVectorWarps));
  const dim3 block(kVectorWarps * 32);
  auto* s = static_cast<cudaStream_t>(stream);
  if constexpr ((std::is_same_v<DG, Nvfp4Atoms> && std::is_same_v<DU, Nvfp4Atoms>) ||
                (std::is_same_v<DG, Mxfp8Atoms> && std::is_same_v<DU, Mxfp8Atoms>)) {
    if (auto staged = LaunchAtomsGlu<DG>(a, stream)) return *staged;
  }
  if constexpr (std::is_same_v<DG, Fp8ScaledSplit> && std::is_same_v<DU, Fp8ScaledSplit>) {
    const auto fast_fp8 = [](const Operand& op) {
      const bool pt = (op.rows_per_scale == op.scale_row_bytes && op.pad >= op.k);
      const bool b128 = (!pt && op.scale_row_bytes == 128U && op.pad == 128U &&
                         (op.rows_per_scale & 127U) == 0U && (op.k & 127U) == 0U);
      return pt || b128;
    };
    if (a.rows >= 2U && a.rows <= 16U && a.outputs > 0U && (a.x2 == nullptr || a.x2 == a.x) &&
        fast_fp8(a.w) && fast_fp8(a.w2) && Blocks(a.outputs, 4U * 2U) >= 32U &&
        VectorOutsDevice()) {
      if (a.rows <= 2U) return LaunchFp8VectorGluOutsCols<2>(a, s);
      if (a.rows <= 4U) return LaunchFp8VectorGluOutsCols<4>(a, s);
      if (a.rows <= 8U) return LaunchFp8VectorGluOutsCols<8>(a, s);
      return LaunchFp8VectorGluOutsCols<16>(a, s);
    }
  }
  if (a.rows <= 1) {
    return LaunchWithPdl(VectorGluKernel<DG, DU, 1>, grid, block, 0, s, a,
                         "llmp.decode.vector_glu");
  }
  if (a.rows <= 2) {
    return LaunchWithPdl(VectorGluKernel<DG, DU, 2>, grid, block, 0, s, a,
                         "llmp.decode.vector_glu");
  }
  if (a.rows <= 4) {
    return LaunchWithPdl(VectorGluKernel<DG, DU, 4>, grid, block, 0, s, a,
                         "llmp.decode.vector_glu");
  }
  if (a.rows <= 8) {
    return LaunchWithPdl(VectorGluKernel<DG, DU, 8>, grid, block, 0, s, a,
                         "llmp.decode.vector_glu");
  }
  return LaunchWithPdl(VectorGluKernel<DG, DU, 16>, grid, block, 0, s, a, "llmp.decode.vector_glu");
}

template <class D, bool kMma>
Status LaunchMatrix(const Args& a, Stream stream) {
  auto* s = static_cast<cudaStream_t>(stream);
  const dim3 block(kTileThreads);
  if (a.tile_rows == 16) {
    TileKernel<D, 16, kMma, false>
        <<<dim3(Blocks(a.outputs, kTileN), Blocks(a.rows, 16)), block, 0, s>>>(a);
  } else {
    TileKernel<D, 64, kMma, false>
        <<<dim3(Blocks(a.outputs, kTileN), Blocks(a.rows, 64)), block, 0, s>>>(a);
  }
  return Launched(kMma ? "llmp.decode.matrix" : "llmp.decode.matrix_fma");
}

// launch.h GroupedVectorRows for a decoder that names its DecoderId (kId),
// else 0 (the tiles).
template <class D, class = void>
struct HasDecoderId : std::false_type {};
template <class D>
struct HasDecoderId<D, std::void_t<decltype(D::kId)>> : std::true_type {};
template <class D>
constexpr std::uint32_t GroupedVectorRowsOf(std::uint32_t k) {
  if constexpr (HasDecoderId<D>::value) {
    return GroupedVectorRows(D::kId, k);
  } else {
    return 0;
  }
}

// GroupedVectorKernel's launch: rows (the pairs an expert may have) 1 to 4.
template <class D, int Cols>
Status LaunchGroupedVectorForm(const Args& a, Stream stream) {
  constexpr int kOuts = 2;
  GroupedVectorKernel<D, Cols, kOuts>
      <<<dim3(Blocks(a.outputs, kGroupedVecWarps * static_cast<std::uint32_t>(kOuts)),
              a.experts_count),
         kGroupedVecWarps * 32, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.grouped");
}

template <class D, int Cols>
Status LaunchGroupedVectorGluForm(const Args& a, Stream stream) {
  const dim3 grid(Blocks(a.outputs, kGroupedVecWarps), a.experts_count);
  auto* const s = static_cast<cudaStream_t>(stream);
  if (a.glu == 0U) {
    GroupedVectorGluKernel<D, Cols, 0><<<grid, kGroupedVecWarps * 32, 0, s>>>(a);
  } else if (a.glu == 5U) {
    GroupedVectorGluKernel<D, Cols, 5><<<grid, kGroupedVecWarps * 32, 0, s>>>(a);
  } else {
    GroupedVectorGluKernel<D, Cols, -1><<<grid, kGroupedVecWarps * 32, 0, s>>>(a);
  }
  return Launched("llmp.decode.grouped_glu");
}

template <class D>
Status LaunchGrouped(const Args& a, Stream stream) {
  auto* s = static_cast<cudaStream_t>(stream);
  // a.rows: a `.rows` declaration's hint (products.cc RunGrouped), else 0.
  if (a.rows >= 1 && a.rows <= 4 &&
      (a.grouped_vector || (a.rows <= GroupedVectorRowsOf<D>(a.w.k) && VectorOutsDevice()))) {
    if (a.rows == 1) return LaunchGroupedVectorForm<D, 1>(a, stream);
    if (a.rows == 2) return LaunchGroupedVectorForm<D, 2>(a, stream);
    if (a.rows <= 4) return LaunchGroupedVectorForm<D, 4>(a, stream);
  }
  if constexpr (!std::is_same_v<typename D::Mma, float>) {
    constexpr bool kScreenedPipe = std::is_same_v<D, AffineSplit> ||
                                   std::is_same_v<D, Mxfp8Split> || std::is_same_v<D, Mxfp8Atoms> ||
                                   std::is_same_v<D, Nvfp4Split> || std::is_same_v<D, Nvfp4Atoms> ||
                                   std::is_same_v<D, Bf16Dense> || std::is_same_v<D, F16Dense>;
    if (a.tile_rows == 64 && PipeTaken(a.tile_form, kScreenedPipe, VectorOutsDevice())) {
      GroupedPipeKernel<D><<<dim3(Blocks(a.outputs, kPipeN), a.experts_count,
                                  GroupedPipeSplit(a.pairs, a.experts_count)),
                             kPipeThreads, 0, s>>>(a);
      return Launched("llmp.decode.grouped");
    }
  }
  const dim3 grid(Blocks(a.outputs, kTileN), a.experts_count);
  if (a.tile_rows == 16) {
    TileKernel<D, 16, !std::is_same_v<typename D::Mma, float>, true>
        <<<grid, kTileThreads, 0, s>>>(a);
  } else {
    TileKernel<D, 64, !std::is_same_v<typename D::Mma, float>, true>
        <<<grid, kTileThreads, 0, s>>>(a);
  }
  return Launched("llmp.decode.grouped");
}

// kGroupedGlu (Q35FUSE): the pipe's GLU form at 64-row tiles, a block per 64
// outputs, expert and grid-z split (GroupedPipeSplit). The planner declares it
// from kGroupedGluMinRows tokens (products.h); fewer rows and the F32-FMA
// decoders are refused, with nothing queued.
template <class D>
Status LaunchGroupedGlu(const Args& a, Stream stream) {
  if (a.rows >= 1 && a.rows <= 8 && a.experts2 != nullptr && SupportedGroupedGlu(a.glu) &&
      (a.grouped_vector || a.rows <= GroupedVectorRowsOf<D>(a.w.k))) {
    if (a.rows == 1) return LaunchGroupedVectorGluForm<D, 1>(a, stream);
    if (a.rows == 2) return LaunchGroupedVectorGluForm<D, 2>(a, stream);
    return LaunchGroupedVectorGluForm<D, 4>(a, stream);
  }
  if constexpr (std::is_same_v<typename D::Mma, float>) {
    (void)a;
    (void)stream;
    return std::unexpected("grouped glu: the decoder has no MMA form");
  } else {
    if (a.tile_rows != 64 || a.experts2 == nullptr || !SupportedGroupedGlu(a.glu))
      return std::unexpected("grouped glu: 64-row tiles, an up table and a supported GLU only");
    GroupedPipeKernel<D, true><<<dim3(Blocks(a.outputs, kPipeN / 2), a.experts_count,
                                      GroupedPipeSplit(a.pairs, a.experts_count)),
                                 kPipeThreads, 0, static_cast<cudaStream_t>(stream)>>>(a);
    return Launched("llmp.decode.grouped_glu");
  }
}

template <class D>
Status LaunchRows(const Args& a, Stream stream) {
  RowsKernel<D><<<a.rows, 128, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.rows");
}

template <class D>
constexpr DecoderKernels KernelsOf() {
  DecoderKernels k;
  k.by_template[static_cast<int>(Template::kVector)] = &LaunchVector<D>;
  k.by_template[static_cast<int>(Template::kVectorGlu)] = &LaunchVectorGlu<D, D>;
  // F32-only decoders never instantiate a narrowing MMA path. Their
  // grouped products use the very same F32 tile loop as MatrixFma.
  if constexpr (!std::is_same_v<typename D::Mma, float>) {
    k.by_template[static_cast<int>(Template::kMatrix)] = &LaunchMatrix<D, true>;
  }
  k.by_template[static_cast<int>(Template::kMatrixFma)] = &LaunchMatrix<D, false>;
  k.by_template[static_cast<int>(Template::kGrouped)] = &LaunchGrouped<D>;
  if constexpr (!std::is_same_v<typename D::Mma, float>) {
    k.by_template[static_cast<int>(Template::kGroupedGlu)] = &LaunchGroupedGlu<D>;
  }
  k.by_template[static_cast<int>(Template::kRows)] = &LaunchRows<D>;
  return k;
}

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_TEMPLATES_CUH_
