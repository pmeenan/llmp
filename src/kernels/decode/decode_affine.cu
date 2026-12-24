// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Core affine vector, MMA tile, Stream-K, 4G32 direct, persistent, cluster multi kernels, and top-level dispatchers.

#include "kernels/decode/decode_affine_common.cuh"

namespace llmp::kernels::decode {

namespace {
using namespace affine_common;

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


// The F32 vector kernels, for what the tensor-core form does not take.
template <bool kGlu>
Status LaunchAffineFallback(const Args& a, Stream stream, bool allow_bias_vec = true) {
  if (allow_bias_vec && affine_dispatch::TryLaunchAffineBiasVector(a, kGlu, stream)) {
    return Launched(kGlu ? "llmp.decode.vector_glu" : "llmp.decode.vector");
  }
  if constexpr (kGlu) {
    return LaunchVectorGlu<AffineSplit, AffineSplit>(a, stream);
  } else {
    return LaunchVector<AffineSplit>(a, stream);
  }
}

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

// A launch's split-K (warps a tile, which sets the summation order). Chosen
// by N, K, the format and the device only, never by rows: the split whose
// last wave of blocks wastes the least of the device (blocks are equal
// work), the smaller split on near ties. K is split only while the grid
// is below one wave of blocks: every block converts the whole input, so
// past that a split multiplies the input's work (K 2560, N 16384, MLX
// groups of 32 at 16 rows took split 4 for a fuller last wave and ran at
// 0.92 of the F32 kernel, 3.9x below N 12288's split 1; F11-2b review). A
// warp keeps at least 4 chunks of K. 0: no split fits the device.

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



// Whether the weight's shape takes the tensor-core form by default: the
// device's measured table (affine_tiles.h) by the product's codes, the
// tiles' form and kind, and, for kAutoRows only, the rows.
template <bool kGlu>
AffineTilesKind AffineKindOf(const Args& a) {
  return !kGlu                   ? AffineTilesKind::kPlain
         : AffineInputs(a) == 1U ? AffineTilesKind::kGlu
                                 : AffineTilesKind::kGlu2;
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
      return affine_dispatch::LaunchFracQ4G256W4A8Impl(a, kGlu, stream);
    }
    const bool w4a16_f32_ok = auto_vec && common_io && a.rows <= kMaxVectorRows &&
                              affine_dispatch::FracQ4G256W4A16F32Fits(a.w) &&
                              (!kGlu || (affine_dispatch::FracQ4G256W4A16F32Fits(a.w2) && a.w2.k == a.w.k &&
                                         (a.x2 == nullptr || a.x2 == a.x) && a.order2 == nullptr));
    if (w4a16_f32_ok) {
      return affine_dispatch::LaunchFracQ4G256W4A16F32(a, kGlu, stream);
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
        return grp32 ? affine_dispatch::LaunchAffineBf16IoVec(a, true, true, s)
                     : affine_dispatch::LaunchAffineBf16IoVec(a, false, true, s);
      }
      return grp32 ? affine_dispatch::LaunchAffineBf16IoVec(a, true, false, s)
                   : affine_dispatch::LaunchAffineBf16IoVec(a, false, false, s);
    }
  }
  if (affine_dispatch::TryLaunchAffineBf16OffsetM1(a, kGlu, stream) || affine_dispatch::TryLaunchAffineZpMmaSmallM(a, kGlu, stream) ||
      affine_dispatch::TryLaunchAffineZpVec128(a, kGlu, stream) || affine_dispatch::TryLaunchAffineBf16OffsetMn(a, kGlu, stream) ||
      affine_dispatch::TryLaunchAffineQmmSmallM(a, kGlu, stream)) {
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


constexpr DecoderKernels AffineSplitKernels() {
  DecoderKernels k = KernelsOf<AffineSplit>();
  k.by_template[static_cast<int>(Template::kVector)] = &LaunchAffineVector<false>;
  k.by_template[static_cast<int>(Template::kVectorGlu)] = &LaunchAffineVector<true>;
  k.by_template[static_cast<int>(Template::kMatrix)] = &LaunchAffineMatrix<true>;
  k.by_template[static_cast<int>(Template::kMatrixFma)] = &LaunchAffineMatrix<false>;
  k.by_template[static_cast<int>(Template::kGrouped)] = &affine_dispatch::LaunchAffineGrouped;
  k.by_template[static_cast<int>(Template::kGroupedGlu)] = &affine_dispatch::LaunchAffineGroupedGlu;
  k.by_template[static_cast<int>(Template::kGroupedCombine)] = &affine_dispatch::LaunchAffineGroupedCombine;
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
  if (affine_dispatch::TryLaunchAffineBf16OffsetM1Multi(ma, s) || affine_dispatch::TryLaunchAffineZpMmaMulti(ma, device, s) ||
      affine_dispatch::TryLaunchAffineZpVec128Multi(ma, device, s) || affine_dispatch::TryLaunchAffineBf16OffsetMnMulti(ma, s) ||
      affine_dispatch::TryLaunchAffineQmmSmallMMulti(ma, device, s)) {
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

const DecoderKernels* AffineKernels(DecoderId id) {
  return id == DecoderId::kAffineSplit      ? &kAffine
         : id == DecoderId::kAffinePermuted ? &kAffinePermuted
                                            : nullptr;
}


Status LaunchAffineVectorMulti(const MultiArgs& a, Stream stream) {
  if (a.num_projs < 2U || a.num_projs > kMaxMultiProjs) {
    return std::unexpected("vector_multi: requires 2 to 4 projections");
  }
  if (affine_dispatch::TryLaunchFracQ4G256W4A8Multi(a, stream)) {
    return Launched("llmp.decode.frac_q4_w4a8_multi");
  }
  if (affine_dispatch::TryLaunchFracQ4G256W4A16F32Multi(a, stream)) {
    return Launched("llmp.decode.frac_q4_w4a16_multi");
  }
  const affine_common::AffineDevice device = affine_common::AffineDeviceOf();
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
      const std::uint32_t gi = affine_common::AffineGroupsPerChunk(a.w[i]);
      const bool oi = affine_common::AffineOffset(a.w[i]);
      const bool fi = (a.w[i].scale_type & kAffineF16Tiles) != 0U;
      MultiArgs sub = a;
      sub.num_projs = 0U;
      std::uint32_t members[kMaxMultiProjs] = {};
      for (std::uint32_t j = i; j < a.num_projs; ++j) {
        if (handled[j]) continue;
        if (affine_common::AffineGroupsPerChunk(a.w[j]) == gi && affine_common::AffineOffset(a.w[j]) == oi &&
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


std::uint32_t AffineDeviceArch() {
  const int arch = affine_common::AffineDeviceOf().arch;
  return arch > 0 ? static_cast<std::uint32_t>(arch) : 0U;
}
std::uint32_t AffineDeviceSms() {
  const int sms = affine_common::AffineDeviceOf().sms;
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


}  // namespace llmp::kernels::decode
