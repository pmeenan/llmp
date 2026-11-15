// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Every template over the affine integer quantization decoder; the act-order
// decoder's row gather, and the input gathers its products run first (D-133).

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>

#include "kernels/decode/affine_tiles.h"
#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/templates.cuh"

namespace llmp::kernels::decode {
namespace {

// The tile templates' element follows the operand: F16 for a model that
// computes in F16 (kAffineF16Tiles), BF16 otherwise; the decoded values are
// the same.
template <bool kMma>
Status LaunchAffineMatrix(const Args& a, Stream stream) {
  if constexpr (kMma) {
    if ((a.w.scale_type & kAffineF16Tiles) != 0)
      return LaunchMatrix<AffineSplitF16, true>(a, stream);
  }
  return LaunchMatrix<AffineSplit, kMma>(a, stream);
}
Status LaunchAffineGrouped(const Args& a, Stream stream) {
  return (a.w.scale_type & kAffineF16Tiles) != 0 ? LaunchGrouped<AffineSplitF16>(a, stream)
                                                 : LaunchGrouped<AffineSplit>(a, stream);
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
//      minus 8 (MLX, whose bias then becomes b + 8 s), exact in the tile
//      element (F16 for kAffineF16Tiles, BF16 otherwise);
//   B: column c holds part c % kParts of input row c / kParts, the F32
//      input split into a sum of kParts elements of that type (F16 two
//      rounded, BF16 three truncated), within 2^-22 or 2^-23 of it. F16
//      first scales each input row by a power of two that puts its largest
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

template <class T>
struct Element2;
template <>
struct Element2<__half> {
  using Type = __half2;
  static constexpr std::uint32_t kMagic = 0x64006400U;  // 1024 in each half
  static constexpr float kMagicValue = 1024.0f;
  static constexpr int kParts = 2;
};
template <>
struct Element2<__nv_bfloat16> {
  using Type = __nv_bfloat162;
  static constexpr std::uint32_t kMagic = 0x43004300U;  // 128 in each half
  static constexpr float kMagicValue = 128.0f;
  static constexpr int kParts = 3;
};

template <class T>
__device__ __forceinline__ float ElementToFloat(T v) {
  if constexpr (std::is_same_v<T, __half>) {
    return __half2float(v);
  } else {
    return __bfloat162float(v);
  }
}

template <class T>
__device__ __forceinline__ std::uint32_t PackPair(T lo, T hi) {
  if constexpr (std::is_same_v<T, __half>) {
    return static_cast<std::uint32_t>(__half_as_ushort(lo)) |
           (static_cast<std::uint32_t>(__half_as_ushort(hi)) << 16U);
  } else {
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
    const std::uint64_t zero_row = (((p.k / p.group) * 4U) + 7U) / 8U;
    b.extra = __ldg(p.biases + (row * zero_row) + (g / 2U));
  } else if (p.biases != nullptr) {
    b.extra = AffineScalarBits(p.biases + at, elem);
  }
  return b;
}

template <class T>
__device__ __forceinline__ AffineGroupValues AffineGroupOf(const Operand& p, AffineGroupBits b,
                                                           std::uint32_t g) {
  const std::uint8_t elem = p.scale_type & kAffineScaleElement;
  AffineGroupValues v;
  v.s = AffineScalar(b.scale, elem);
  float centre = 0.0f;
  if ((p.scale_type & kAffineZeroPoint) != 0) {
    centre = static_cast<float>((g & 1U) != 0 ? (b.extra >> 4U) & 15U : b.extra & 15U);
  } else if (p.biases != nullptr) {
    centre = 8.0f;
    v.o = fmaf(8.0f, v.s, AffineScalar(b.extra, elem));
  }
  const T c = FromFloat<T>(Element2<T>::kMagicValue + centre);  // exact
  v.centre = PackPair(c, c);
  return v;
}

// Shared-memory staging (cp.async, 16 bytes a lane; 16 lanes copy a row's
// 256-byte run, as the F32 vector kernel streams a row) and the reads of a
// lane's code words from it.
__device__ __forceinline__ void CpAsync16(void* to, const void* from) {
  const auto at = static_cast<std::uint32_t>(__cvta_generic_to_shared(to));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(at), "l"(from) : "memory");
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
inline constexpr int kAffineMt = 1;
inline constexpr int kAffineStages = 2;
inline constexpr std::uint32_t kAffineSharedBytes =
    kAffineWarps * kAffineStages * 16U * kAffineMt * kAffinePitch;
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
// after parts 0 to e - 1, rounded (F16) or truncated (BF16) to the element;
// the parts sum to the input within 2^-22 (two F16) or 2^-23 (three BF16).
template <class T>
__device__ __forceinline__ void InputPart(const float (&v)[8], std::uint32_t e,
                                          std::uint32_t (&out)[4]) {
  constexpr int kParts = Element2<T>::kParts;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    std::uint32_t bits[8];
#pragma unroll
    for (int l = 0; l < 8; ++l) bits[l] = __float_as_uint(v[l]);
#pragma unroll
    for (int s = 0; s + 1 < kParts; ++s) {
      if (static_cast<std::uint32_t>(s) < e) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const float high = __uint_as_float(bits[l] & 0xFFFF0000U);
          bits[l] = __float_as_uint(__uint_as_float(bits[l]) - high);
        }
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) out[u] = __byte_perm(bits[u], bits[u + 4], 0x7632);
  } else {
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

// kGlu: gate (a.w) and up (a.w2), each a warp of its own beside the
// other's (the up's reads a.x2 when set), joined through shared memory;
// kOffset: the weights carry biases (the input's sums are needed); kNt: n-tiles of
// columns, column c the part c % kParts of input row c / kParts; kP:
// groups a chunk of kAffineChunk values (1, 2 or 4: groups of 128 or more,
// 64, 32). A lane reads each group's words at q: the chunk's mma steps
// take one group each, which then takes its scale.
template <class T, int kNt, int kP, bool kGlu, bool kOffset>
__global__ void __launch_bounds__(kAffineWarps * 32)
    AffineVectorKernel(const Args a, const std::uint32_t split, const std::uint32_t xrows,
                       const std::uint32_t sub) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kWays = kGlu ? 2U : 1U;  // warps a tile and split part
  constexpr std::uint32_t kParts = Element2<T>::kParts;
  constexpr int kMt = kAffineMt;
  constexpr int kStages = kAffineStages;
  constexpr int kRows = 2 * kMt;  // weight rows a lane: g + 8 r
  constexpr std::uint32_t kTileRows = 16U * kMt;
  constexpr int kWpl = 4 / kP;  // a lane's code words of a group in a chunk
  constexpr std::uint32_t kGroupBytes = kAffineChunkBytes / kP;
  constexpr std::uint32_t kPitch = kAffinePitch;
  constexpr std::uint32_t kStageBytes = kTileRows * kPitch;
  constexpr std::uint32_t kCols = (8U * kNt) + 1U;  // a row's sums in shared memory, padded
  static_assert(kAffineStageChunks == 4, "a stage's chunks are the lanes q");
  static_assert(kTileRows * kCols * 4U <= kStages * kStageBytes, "the sums fit in the stages");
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
  // Split parts start on even chunks (a row's 128-byte lines).
  const std::uint32_t pairs = (chunks + 1U) / 2U;
  const std::uint32_t c = min(2U * ((kw * pairs) / split), chunks);
  const std::uint32_t c_end = n0 < a.outputs ? min(2U * (((kw + 1U) * pairs) / split), chunks) : c;
  const std::uint32_t stages = (c_end - c + kAffineStageChunks - 1U) / kAffineStageChunks;
  // The block's stages: its longest split part's (every warp takes part in
  // each stage's copies and barrier).
  const auto part_begin = [&](std::uint32_t s) { return min(2U * ((s * pairs) / split), chunks); };
  std::uint32_t block_stages = 0;
  for (std::uint32_t s = 0; s < split; ++s)
    block_stages =
        max(block_stages,
            (part_begin(s + 1U) - part_begin(s) + kAffineStageChunks - 1U) / kAffineStageChunks);

  // By value: a reference chosen at run time would read the parameters
  // through a local copy of them.
  const Operand p = op == 0U ? a.w : a.w2;
  const std::uint32_t first = op == 0U ? a.first : a.first2;
  std::uint32_t row[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r)  // rows past the outputs read the last one; dropped
    row[r] = first + min(n0 + g + (8U * static_cast<std::uint32_t>(r)), a.outputs - 1U);
  const auto group_of = [&](std::uint32_t chunk, int sub) {
    return ((chunk * kAffineChunk) / p.group) + static_cast<std::uint32_t>(sub);
  };

  // A stage's copies: lane / 16 picks the row of each pair, lane % 16 its
  // 16 bytes of the row's run (chunk (lane % 16) / 4).
  std::uint8_t* const staged = affine_shared + (warp * kStages * kStageBytes);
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
  const std::uint32_t inputs = a.x2 != nullptr && a.x2 != a.x ? 2U : 1U;  // AffineInputs
  const std::uint32_t cols = a.rows * kParts;
  const std::uint32_t sub_words = sub * 16U;
  uint4* const xsplit = reinterpret_cast<uint4*>(xs + (kStages * split * xrows * kXStage));
  float* const xsum = reinterpret_cast<float*>(xsplit + (inputs * split * cols * sub_words));
  // F16 (AffineScaleBytes): each input row's power-of-two scale, [input][row].
  constexpr bool kScaled = std::is_same_v<T, __half>;
  float* const xscale = xsum + (kOffset ? inputs * split * a.rows * 16U : 0U);
  const std::uint32_t self = kGlu && inputs == 2U ? op : 0U;
  const uint4* const bsplit = xsplit + (((self * split) + kw) * cols * sub_words);
  const float* const bsum = xsum + (((self * split) + kw) * a.rows * 16U);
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
          v0 = __ldg(xp);
          v1 = __ldg(xp + 1);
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
  const auto issue = [&](std::uint32_t st) {
    issue_x(st);
    const std::uint32_t c0 = c + (st * kAffineStageChunks);
    if (st < stages && c0 + (copy_byte / kAffineChunkBytes) < c_end) {
      std::uint8_t* to = staged + ((st % kStages) * kStageBytes);
      const std::uint8_t* from = p.data + (c0 * kAffineChunkBytes) + copy_byte;
#pragma unroll
      for (std::uint32_t i = 0; i < kTileRows / 2U; ++i) {
        const std::uint32_t lr = (2U * i) + copy_row;
        const std::uint32_t out = min(n0 + lr, a.outputs - 1U);
        CpAsync16(to + (lr * kPitch) + (copy_byte ^ AffineSwizzle<kP>(lr)),
                  from + ((first + out) * static_cast<std::uint64_t>(p.row_bytes)));
      }
    }
    CpAsyncCommit();
  };
  // A stage's groups: lane q loads chunk q's for its rows; the lanes of its
  // row read them by shuffle.
  const auto load_groups = [&](std::uint32_t st, AffineGroupBits(&gb)[kRows][kP]) {
    const std::uint32_t cc = c + (st * kAffineStageChunks) + q;
    if (st < stages && cc < c_end) {
#pragma unroll
      for (int r = 0; r < kRows; ++r)
#pragma unroll
        for (int s = 0; s < kP; ++s) gb[r][s] = AffineGroupLoad(p, row[r], group_of(cc, s));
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
#pragma unroll
    for (int s = 0; s < kP; ++s) {
      AffineGroupValues gv[kRows];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        AffineGroupBits bits;
        const auto from = static_cast<int>((g << 2U) | u);
        bits.scale = __shfl_sync(0xFFFFFFFFU, gb[r][s].scale, from);
        bits.extra = __shfl_sync(0xFFFFFFFFU, gb[r][s].extra, from);
        gv[r] = AffineGroupOf<T>(p, bits, group_of(cc, s));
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
        const std::uint32_t slot = (((((u % sub) * 4U) + static_cast<std::uint32_t>(i)) * 4U) + q);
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
            for (int j = 0; j < kNt; ++j) Mma<T>(part[m][j], af, xb[j][j0], xb[j][j0 + 1]);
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
              ((c0 / kParts) * 16U) + (u * kP) + static_cast<std::uint32_t>(s);
          const std::uint32_t at1 =
              (((c0 + 1U) / kParts) * 16U) + (u * kP) + static_cast<std::uint32_t>(s);
          s0[j] = c0 < cols ? bsum[at0] : 0.0f;
          s1[j] = c0 + 1U < cols ? bsum[at1] : 0.0f;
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
#if __CUDA_ARCH__ >= 900
  if (c < c_end && (copy_byte % 128U) == 0U) {
    const std::uint8_t* from = p.data + (c * kAffineChunkBytes) + copy_byte;
#pragma unroll
    for (std::uint32_t i = 0; i < kTileRows / 2U; ++i) {
      const std::uint32_t out = min(n0 + (2U * i) + copy_row, a.outputs - 1U);
      asm volatile("prefetch.global.L2 [%0];"
                   :
                   : "l"(from + ((first + out) * static_cast<std::uint64_t>(p.row_bytes))));
    }
  }
  cudaGridDependencySynchronize();
#endif
  asm volatile("" : : : "memory");
  AffineGroupBits gq[kStages][kRows][kP] = {};
#pragma unroll
  for (int st = 0; st + 1 < kStages; ++st) {
    issue(static_cast<std::uint32_t>(st));
    load_groups(static_cast<std::uint32_t>(st), gq[st]);
  }
  // F16: each input row's scale 2^(15 - e), its largest |x| over all of K
  // in [2^(e - 1), 2^e) (frexpf's e), so the scaled largest is in
  // [2^14, 2^15) (a maximum, so independent of the order and of the
  // other rows); 1 for a row of zeros or one holding an infinity or NaN
  // (its output is then the F32 kernel's inf or NaN as well). Written
  // before the first stage's barrier, read by convert and the epilogue.
  if constexpr (kScaled) {
    // Every thread a stretch of each row: the largest |x|'s bits (an
    // unsigned maximum orders finite values as their magnitudes and puts
    // infinities and NaNs above them), joined in shared memory.
    auto* const most = reinterpret_cast<std::uint32_t*>(xscale);
    const std::uint32_t k4 = a.w.k / 4U;
    if (threadIdx.x < inputs * a.rows) most[threadIdx.x] = 0U;
    __syncthreads();
    for (std::uint32_t it = 0; it < inputs * a.rows; ++it) {
      const std::uint32_t t = it % a.rows;
      const auto* xp = reinterpret_cast<const uint4*>((it < a.rows ? a.x : a.x2) +
                                                      (static_cast<std::uint64_t>(t) * a.x_stride));
      std::uint32_t m = 0U;
#pragma unroll 4
      for (std::uint32_t i = threadIdx.x; i < k4; i += kAffineWarps * 32U) {
        const uint4 v = __ldg(xp + i);
        m = max(m, max(max(v.x & 0x7FFFFFFFU, v.y & 0x7FFFFFFFU),
                       max(v.z & 0x7FFFFFFFU, v.w & 0x7FFFFFFFU)));
      }
      m = __reduce_max_sync(0xFFFFFFFFU, m);
      if (lane == 0U) atomicMax(most + it, m);
    }
    __syncthreads();
    if (threadIdx.x < inputs * a.rows) {
      const std::uint32_t m = most[threadIdx.x];
      float scale = 1.0f;
      if (m != 0U && m < 0x7F800000U) {
        int e = 0;
        (void)frexpf(__uint_as_float(m), &e);  // m in [2^(e - 1), 2^e)
        const int k = max(-126, min(126, 15 - e));
        scale = __int_as_float((127 + k) << 23);
      }
      xscale[threadIdx.x] = scale;
    }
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
      const std::uint8_t* at = staged + (static_cast<std::uint32_t>(k) * kStageBytes);
      const std::uint32_t c0 = c + (sk * kAffineStageChunks);
#pragma unroll 1  // one chunk's code, run four times
      for (std::uint32_t u = 0; u < kAffineStageChunks; ++u) {
        if (u % sub == 0U) {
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
  // split parts in warp order, then a row's parts in order.
  if (kw != 0U || op != 0U || n0 >= a.outputs) return;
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
  for (std::uint32_t idx = lane; idx < kTileRows * a.rows; idx += 32U) {
    const std::uint32_t r = idx % kTileRows;
    const std::uint32_t t = idx / kTileRows;
    const std::uint32_t n = n0 + r;
    if (n >= a.outputs) continue;
    float* out = a.y + (static_cast<std::uint64_t>(t) * a.y_stride) + n;
    // F16: the row's input scale undone (a power of two, exact).
    float gate = row_sum(warp, r, t);
    if constexpr (kScaled) gate *= InversePow2(xscale[t]);
    if constexpr (kGlu) {
      float up = row_sum(warp + split, r, t);
      if constexpr (kScaled) up *= InversePow2(xscale[((inputs - 1U) * a.rows) + t]);
      *out =
          Glu(a.glu, gate * RowScale(a.w, a.first + n), up * RowScale(a.w2, a.first2 + n), a.limit);
    } else {
      *out = gate * RowScale(a.w, a.first + n);
    }
  }
#else
  (void)a;
  (void)split;
  (void)xrows;
  (void)sub;
  __trap();  // the host never launches it below sm_80
#endif
}

// The current device's SMs and whether it has mma.sync (sm_80 on).
struct AffineDevice {
  int sms = 0;
  int arch = 0;  // major * 10 + minor
  bool mma = false;
};
AffineDevice AffineDeviceOf() {
  // (arch << 16 | sms) + 1, negated without mma; 0 unknown
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return {};
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v != 0) {
      const int packed = (v > 0 ? v : -v) - 1;
      return {.sms = packed & 0xFFFF, .arch = packed >> 16, .mma = v > 0};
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
  const AffineDevice d{.sms = sms, .arch = (major * 10) + minor, .mma = major >= 8};
  const int packed = ((d.arch << 16) | sms) + 1;
  if (device < 16) cache[device].store(d.mma ? packed : -packed, std::memory_order_relaxed);
  return d;
}

// Groups a chunk of kAffineChunk values (1, 2 or 4), or 0 (VectorKernel's).
std::uint32_t AffineGroupsPerChunk(const Operand& p) {
  if (p.bits != 4 || p.group == 0 || p.group % 32U != 0 || p.k % p.group != 0 ||
      p.k % kAffineChunk != 0)
    return 0;
  if (reinterpret_cast<std::uintptr_t>(p.data) % 16U != 0 || p.row_bytes % 16U != 0) return 0;
  return p.group % 128U == 0 ? 1U : p.group == 64U ? 2U : p.group == 32U ? 4U : 0U;
}

// The F32 vector kernels, for what the tensor-core form does not take.
template <bool kGlu>
Status LaunchAffineFallback(const Args& a, Stream stream) {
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
template <class T, int kNt, int kP, bool kGlu, bool kOffset>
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
      static_cast<std::uint32_t>(optin) >= kAffineSharedBytes &&
      cudaFuncSetAttribute(AffineVectorKernel<T, kNt, kP, kGlu, kOffset>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, optin) == cudaSuccess;
  if (device < 16) cache[device].store(ok ? optin : -1, std::memory_order_relaxed);
  return ok ? static_cast<std::uint32_t>(optin) : 0U;
}
template <class T, int kP, bool kGlu, bool kOffset>
int AffineBlocksPerSm() {
  static std::atomic<int> cache[16] = {};  // blocks + 1; 0 unknown
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v != 0) return v - 1;
  }
  int blocks = 0;
  if (AffinePrepare<T, 1, kP, kGlu, kOffset>() == 0 ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks, AffineVectorKernel<T, 1, kP, kGlu, kOffset>, kAffineWarps * 32,
          kAffineSharedBytes) != cudaSuccess ||
      blocks < 0)
    blocks = 0;
  blocks = std::min(blocks, kAffineResidentBlocks);
  if (device < 16) cache[device].store(blocks + 1, std::memory_order_relaxed);
  return blocks;
}
// The shared bytes a block may give its staged input: what the codes leave
// of the device's share of an SM for AffineBlocksPerSm's blocks (so the
// residency, and the shape chosen from it, never depends on the rows).
template <class T, int kP, bool kGlu, bool kOffset>
std::uint32_t AffineXBytes(std::uint32_t optin) {
  static std::atomic<int> cache[16] = {};  // bytes + 1; 0 unknown
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v != 0) return static_cast<std::uint32_t>(v - 1);
  }
  const int blocks = AffineBlocksPerSm<T, kP, kGlu, kOffset>();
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
  constexpr std::uint32_t kBytes = kAffineSharedBytes;
  const std::uint32_t bytes = per_block > kBytes ? per_block - kBytes : 0U;
  if (device < 16) cache[device].store(static_cast<int>(bytes) + 1, std::memory_order_relaxed);
  return bytes;
}

// Launches an instance, programmatically (PDL) where the device and the
// instance's binary take it (sm_90 on): its prologue overlaps the previous
// kernel's tail. false when the launch fails.
template <class Kernel>
bool AffineLaunch(Kernel kernel, dim3 grid, std::uint32_t bytes, cudaStream_t s, const Args& a,
                  std::uint32_t split, std::uint32_t xrows, std::uint32_t sub) {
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
      int major = 0;
      programmatic = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) ==
                         cudaSuccess &&
                     major >= 9 && cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess &&
                     attributes.binaryVersion >= 90 && attributes.ptxVersion >= 90;
      if (device < 16) cache[device].store(programmatic ? 2 : 1, std::memory_order_relaxed);
    }
  }
  if (programmatic) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = dim3(kAffineWarps * 32);
    config.dynamicSmemBytes = bytes;
    config.stream = s;
    config.attrs = &attribute;
    config.numAttrs = 1;
    if (cudaLaunchKernelEx(&config, kernel, a, split, xrows, sub) == cudaSuccess) return true;
    (void)cudaGetLastError();  // the fallback reports its own launch
    return false;
  }
  kernel<<<grid, kAffineWarps * 32, bytes, s>>>(a, split, xrows, sub);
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
std::uint32_t AffineInputs(const Args& a) { return a.x2 != nullptr && a.x2 != a.x ? 2U : 1U; }
// F16 tiles prescale each input row by a power of two (its inverse folded
// into the output), one F32 a row and input after the input's other room.
template <class T>
std::uint32_t AffineScaleBytes(std::uint32_t inputs, std::uint32_t rows) {
  return std::is_same_v<T, __half> ? inputs * rows * 4U : 0U;
}
template <class T, int kP, bool kGlu, bool kOffset>
std::uint32_t AffineSplitOf(const Args& a, int sms) {
  constexpr std::uint32_t kWays = kGlu ? 2U : 1U;
  const std::uint32_t chunks = a.w.k / kAffineChunk;
  const int resident = AffineBlocksPerSm<T, kP, kGlu, kOffset>();
  if (resident < 1) return 0;
  const std::uint64_t tiles = (a.outputs + 15U) / 16U;
  const auto slots =
      static_cast<std::uint64_t>(std::max(sms, 1)) * static_cast<std::uint64_t>(resident);
  const std::uint32_t optin = AffinePrepare<T, 1, kP, kGlu, kOffset>();
  const std::uint64_t blocks1 = (tiles + (kAffineWarps / kWays) - 1U) / (kAffineWarps / kWays);
  // One chunk's split inputs at the most rows (the split never depends on
  // the rows) within the shared memory, and 4 chunks a warp.
  const auto fits = [&](std::uint32_t split) {
    const std::uint32_t most = AffineInputs(a) * split * kMaxVectorRows;
    return (split == 1U || chunks >= split * 4U) &&
           kAffineSharedBytes + (most * Element2<T>::kParts * 256U) + (kOffset ? most * 64U : 0U) +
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

template <class T, int kP, bool kGlu, bool kOffset>
Status LaunchAffineVectorAs(const Args& a, int sms, Stream stream) {
  const std::uint32_t split = AffineSplitOf<T, kP, kGlu, kOffset>(a, sms);
  if (split == 0) return LaunchAffineFallback<kGlu>(a, stream);
  constexpr std::uint32_t kWays = kGlu ? 2U : 1U;
  const std::uint32_t tiles = (a.outputs + 15U) / 16U;
  const std::uint32_t per_block = kAffineWarps / (split * kWays);
  const dim3 grid((tiles + per_block - 1U) / per_block);
  auto* s = static_cast<cudaStream_t>(stream);
  // n-tiles of columns: a row's parts each a column.
  // The input rows staged for the block: as many as the device's shared
  // memory beyond the codes' takes (a GLU's separate up input is not staged).
  const auto launch = [&]<int kNt>() {
    const std::uint32_t optin = AffinePrepare<T, kNt, kP, kGlu, kOffset>();
    if (optin == 0) return false;
    constexpr std::uint32_t kRowBytes = kAffineStages * kAffineStageChunks * kAffineChunk * 4U;
    const std::uint32_t budget = AffineXBytes<T, kP, kGlu, kOffset>(optin);
    // The split inputs first, for a stage's chunks if they fit (else two,
    // else one: AffineSplitOf keeps one chunk's room at 16 rows), then the
    // staged rows.
    const std::uint32_t parts = AffineInputs(a) * split * a.rows * Element2<T>::kParts;
    const std::uint32_t sums = (kOffset ? AffineInputs(a) * split * a.rows * 16U * 4U : 0U) +
                               AffineScaleBytes<T>(AffineInputs(a), a.rows);
    std::uint32_t sub = kAffineStageChunks;
    while (sub > 1U && (parts * sub * 256U) + sums > budget) sub /= 2U;
    const std::uint32_t need = (parts * sub * 256U) + sums;
    std::uint32_t xrows = 0;
    if (AffineInputs(a) == 1U && budget > need)
      xrows = min(a.rows, (budget - need) / (kRowBytes * split));
    const std::uint32_t bytes = kAffineSharedBytes + (xrows * split * kRowBytes) + need;
    if (bytes > optin) return false;
    return AffineLaunch(AffineVectorKernel<T, kNt, kP, kGlu, kOffset>, grid, bytes, s, a, split,
                        xrows, sub);
  };
  constexpr std::uint32_t kParts = Element2<T>::kParts;
  const std::uint32_t columns = (a.rows * kParts) + 7U;
  bool ok = false;
  if (columns < 16U) {
    ok = launch.template operator()<1>();
  } else if (columns < 24U) {
    ok = launch.template operator()<2>();
  } else if (kParts == 2U || columns < 40U) {
    ok = launch.template operator()<4>();
  } else {
    ok = launch.template operator()<6>();
  }
  if (!ok) return LaunchAffineFallback<kGlu>(a, stream);
  return Launched(kGlu ? "llmp.decode.vector_glu" : "llmp.decode.vector");
}

template <class T, bool kGlu, bool kOffset>
Status LaunchAffineVectorGroups(const Args& a, std::uint32_t groups, int sms, Stream stream) {
  return groups == 1U   ? LaunchAffineVectorAs<T, 1, kGlu, kOffset>(a, sms, stream)
         : groups == 2U ? LaunchAffineVectorAs<T, 2, kGlu, kOffset>(a, sms, stream)
                        : LaunchAffineVectorAs<T, 4, kGlu, kOffset>(a, sms, stream);
}

template <class T, bool kGlu>
Status LaunchAffineVectorElement(const Args& a, std::uint32_t groups, bool offset, int sms,
                                 Stream stream) {
  return offset ? LaunchAffineVectorGroups<T, kGlu, true>(a, groups, sms, stream)
                : LaunchAffineVectorGroups<T, kGlu, false>(a, groups, sms, stream);
}

bool AffineOffset(const Operand& p) {
  return (p.scale_type & kAffineZeroPoint) == 0 && p.biases != nullptr;
}

// Whether the weight's shape takes the tensor-core form by default: the
// device's measured table (affine_tiles.h) by the product's codes, the
// tiles' form and kind, and, for kAutoRows only, the rows.
template <bool kGlu>
bool AffineTilesPay(const Args& a, std::uint32_t groups, const AffineDevice& device) {
  const std::uint64_t codes = static_cast<std::uint64_t>(a.outputs) * a.w.k / 2U * (kGlu ? 2U : 1U);
  // An act-order GLU's two gathered inputs were not measured (F32).
  if (kGlu && AffineInputs(a) != 1U) return false;
  return AffineTilesRule(device.arch, device.sms, (a.w.scale_type & kAffineF16Tiles) != 0, groups,
                         AffineOffset(a.w), kGlu, codes, a.rows,
                         a.vector_path == VectorPath::kAutoRows);
}

template <bool kGlu>
Status LaunchAffineVector(const Args& a, Stream stream) {
  const std::uint32_t groups = AffineGroupsPerChunk(a.w);  // a chunk's
  const AffineDevice device = AffineDeviceOf();
  const auto x_aligned = [&](const float* x) {
    return x == nullptr || (reinterpret_cast<std::uintptr_t>(x) % 16U == 0 && a.x_stride % 4U == 0);
  };
  bool fast = a.vector_path != VectorPath::kF32 && groups != 0 && device.mma && a.rows >= 1 &&
              a.rows <= kMaxVectorRows && a.outputs != 0 && x_aligned(a.x) &&
              (a.vector_path == VectorPath::kTiles || AffineTilesPay<kGlu>(a, groups, device));
  if constexpr (kGlu) {
    fast = fast && AffineGroupsPerChunk(a.w2) == groups && a.w2.k == a.w.k && x_aligned(a.x2) &&
           AffineOffset(a.w2) == AffineOffset(a.w) &&
           ((a.w.scale_type ^ a.w2.scale_type) & kAffineF16Tiles) == 0;
  }
  if (!fast) return LaunchAffineFallback<kGlu>(a, stream);
  const bool offset = AffineOffset(a.w);
  if ((a.w.scale_type & kAffineF16Tiles) != 0)
    return LaunchAffineVectorElement<__half, kGlu>(a, groups, offset, device.sms, stream);
  return LaunchAffineVectorElement<__nv_bfloat16, kGlu>(a, groups, offset, device.sms, stream);
}

constexpr DecoderKernels AffineSplitKernels() {
  DecoderKernels k = KernelsOf<AffineSplit>();
  k.by_template[static_cast<int>(Template::kVector)] = &LaunchAffineVector<false>;
  k.by_template[static_cast<int>(Template::kVectorGlu)] = &LaunchAffineVector<true>;
  k.by_template[static_cast<int>(Template::kMatrix)] = &LaunchAffineMatrix<true>;
  k.by_template[static_cast<int>(Template::kMatrixFma)] = &LaunchAffineMatrix<false>;
  k.by_template[static_cast<int>(Template::kGrouped)] = &LaunchAffineGrouped;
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
  const std::int32_t lo = __ldg(a.offsets + e);
  const std::int32_t hi = __ldg(a.offsets + e + 1);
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

template <class T>
__global__ void __launch_bounds__(256) DequantRowsKernel(const DequantRowsArgs a) {
  const std::uint32_t segs = a.w.k / kSegment;
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * segs;
  T* out = static_cast<T*>(a.out);
  for (std::uint64_t i = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       i < total; i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    const auto r = static_cast<std::uint32_t>(i / segs);
    const auto seg = static_cast<std::uint32_t>(i % segs);
    Values v;
    AffineSplit::Load(a.w, a.first + r, seg, v);
    union {
      T h[kSegment];
      uint4 q[2];
    } packed;
#pragma unroll
    for (std::uint32_t j = 0; j < kSegment; ++j) packed.h[j] = FromFloat<T>(v[j]);
    auto* o = reinterpret_cast<uint4*>(out + (static_cast<std::uint64_t>(r) * a.w.k) +
                                       (static_cast<std::uint64_t>(seg) * kSegment));
    o[0] = packed.q[0];
    o[1] = packed.q[1];
  }
}

template <class T>
__global__ void __launch_bounds__(256) ConvertInputKernel(const ConvertInputArgs a) {
  T* out = static_cast<T*>(a.out);
  for (std::uint32_t t = blockIdx.y; t < a.rows; t += gridDim.y) {
    const float* x = a.x + (static_cast<std::uint64_t>(t) * a.x_stride);
    T* o = out + (static_cast<std::uint64_t>(t) * a.k);
    for (std::uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < a.k;
         i += gridDim.x * blockDim.x) {
      const std::uint32_t c = a.order != nullptr ? __ldg(a.order + i) : i;
      o[i] = FromFloat<T>(c < a.k ? __ldg(x + c) : 0.0f);
    }
  }
}

}  // namespace

Status LaunchDequantRows(const DequantRowsArgs& a, Stream stream) {
  if (a.rows == 0 || a.w.k == 0) return {};
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * (a.w.k / kSegment);
  const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>((total + 255U) / 256U, 65535U));
  auto* s = static_cast<cudaStream_t>(stream);
  if (a.f16) {
    DequantRowsKernel<__half><<<blocks, 256, 0, s>>>(a);
  } else {
    DequantRowsKernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(a);
  }
  return Launched("llmp.decode.dequant_rows");
}

Status LaunchConvertInput(const ConvertInputArgs& a, Stream stream) {
  if (a.k == 0 || a.rows == 0) return {};
  const dim3 grid(min((a.k + 255U) / 256U, 64U), min(a.rows, 65535U));
  auto* s = static_cast<cudaStream_t>(stream);
  if (a.f16) {
    ConvertInputKernel<__half><<<grid, 256, 0, s>>>(a);
  } else {
    ConvertInputKernel<__nv_bfloat16><<<grid, 256, 0, s>>>(a);
  }
  return Launched("llmp.decode.convert_input");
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

}  // namespace llmp::kernels::decode
