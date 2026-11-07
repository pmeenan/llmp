// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// G6a's instruction probe (docs/experiments/m35-g6a-mxfp8-mma/README.md §1):
// sm_120/121's `mma.sync.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`
// with E2M1 A (MXFP4 weights) and E4M3 B (MXFP8 activations), each with one
// UE8M0 scale per 32 values along K, against an FP64 reference, and the
// dense issue rate of it and its neighbours. Built and run by probe.sh.
//
// Numerics. Each tile is 16x64 E2M1 times 64x8 E4M3 as two K blocks of 32,
// one MMA each, accumulated in F32 as GGML's MMQ loop does. The A codes
// cover all 16 E2M1 codes and the B codes all 254 finite E4M3 codes (the
// subnormals and +-448 included). Cases, 64 tiles each:
//   random     scale codes 127 +- 8
//   tiny       scale codes 77..87 per operand (block scales 2^-100..2^-80,
//              every product still an F32 normal)
//   huge       scale codes 177..182 per operand (block scales 2^100..2^110,
//              sums up to about 2^126, below F32's 2^128)
//   extreme    per tile and K block, A's scale byte one of 0, 1, 253, 254
//              (2^-127 .. 2^127, the UE8M0 ends) and B's 254 minus it, so
//              each block's product scale is 1
//   mixed      each row's and column's two blocks drawn independently
//              across 77..182, so one output adds a tiny and a huge block
//   zero       the extreme case with whole zero blocks: a zero A block on
//              rows 0, 3, ..., a zero B block on even columns, row 15 all zero
//   f32-sub    scale codes 64 per operand: block products of 2^-136 and
//              below, F32 subnormals (informational: the accumulator's
//              denormal handling, not the layout)
// For each output the error is |d - ref| / sum |products| (the reference's
// own magnitude); a zero sum must give an exact 0. The `random` case also
// runs the other register layouts (E2M1 in bits [3:0], the other scale
// thread map) to show that only the chosen one is right.
//
// Rate. Dense independent MMA chains (four per warp, 8 blocks of 4 warps per
// SM), the fastest of five launches after a warm-up; TFLOP/s-equivalent is
// 2*M*N*K per MMA.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(x)                                                              \
  do {                                                                        \
    cudaError_t e_ = (x);                                                     \
    if (e_ != cudaSuccess) {                                                  \
      std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

constexpr int kM = 16, kN = 8, kBlock = 32, kBlocks = 2, kK = kBlock * kBlocks;

struct Tile {
  uint8_t a[kM][kK];          // E2M1 codes, 0..15
  uint8_t b[kK][kN];          // E4M3 codes
  uint8_t sa[kM][kBlocks];    // UE8M0
  uint8_t sb[kN][kBlocks];
};

// layout bit 0: E2M1 in bits [3:0] (else [5:2]); bit 1: the scale map
// row = lane/4 + ((lane%4)/2)*8 (else GGML's lane/4 + (lane%2)*8).
__global__ void TileKernel(const Tile* tiles, float* out, int layout) {
  const Tile& t = tiles[blockIdx.x];
  const int lane = threadIdx.x, g = lane / 4, q = lane % 4;
  const int shift = (layout & 1) ? 0 : 2;
  const int srow = (layout & 2) ? g + ((q / 2) * 8) : g + ((lane % 2) * 8);
  float d[4] = {0, 0, 0, 0};
  for (int kb = 0; kb < kBlocks; ++kb) {
    const int k0 = kb * kBlock;
    uint32_t a[4], b[2];
    for (int r = 0; r < 4; ++r) {
      const int row = g + ((r & 1) ? 8 : 0);
      const int col = k0 + (q * 4) + ((r & 2) ? 16 : 0);
      uint32_t v = 0;
      for (int i = 0; i < 4; ++i) v |= uint32_t(t.a[row][col + i] << shift) << (8 * i);
      a[r] = v;
    }
    for (int r = 0; r < 2; ++r) {
      const int k = k0 + (q * 4) + (r ? 16 : 0);
      uint32_t v = 0;
      for (int i = 0; i < 4; ++i) v |= uint32_t(t.b[k + i][g]) << (8 * i);
      b[r] = v;
    }
    const uint32_t sa = t.sa[srow][kb];
    const uint32_t sb = t.sb[g][kb];
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
  }
  float* o = out + (blockIdx.x * kM * kN);
  o[(g * kN) + (q * 2)] = d[0];
  o[(g * kN) + (q * 2) + 1] = d[1];
  o[((g + 8) * kN) + (q * 2)] = d[2];
  o[((g + 8) * kN) + (q * 2) + 1] = d[3];
}

double E2m1(uint8_t c) {
  static const double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  return (c & 8) ? -v[c & 7] : v[c & 7];
}
double E4m3(uint8_t c) {
  const int e = (c >> 3) & 15, m = c & 7;
  const double mag = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + (m / 8.0), e - 7);
  return (c & 0x80) ? -mag : mag;
}
double Ue8m0(uint8_t c) { return std::ldexp(1.0, int(c) - 127); }

enum Case { kRandom, kTiny, kHuge, kExtreme, kMixed, kZero, kSub, kCases };
const char* const kNames[kCases] = {"random", "tiny", "huge", "extreme", "mixed", "zero", "f32-sub"};

std::vector<Tile> Make(Case c, std::mt19937& rng) {
  std::vector<Tile> tiles(64);
  std::uniform_int_distribution<int> code4(0, 15), byte(0, 255), coin(0, 3);
  auto finite_e4m3 = [&] {
    for (;;) {
      const int v = byte(rng);
      if ((v & 0x7F) != 0x7F) return uint8_t(v);
    }
  };
  auto in = [&](int lo, int hi) { return uint8_t(std::uniform_int_distribution<int>(lo, hi)(rng)); };
  const uint8_t ends[4] = {0, 1, 253, 254};
  for (Tile& t : tiles) {
    for (auto& r : t.a) for (auto& v : r) v = uint8_t(code4(rng));
    for (auto& r : t.b) for (auto& v : r) v = finite_e4m3();
    const uint8_t end[kBlocks] = {ends[coin(rng)], ends[coin(rng)]};
    for (int kb = 0; kb < kBlocks; ++kb) {
      for (int m = 0; m < kM; ++m) {
        switch (c) {
          case kTiny: t.sa[m][kb] = in(77, 87); break;
          case kHuge: t.sa[m][kb] = in(177, 182); break;
          case kExtreme:
          case kZero: t.sa[m][kb] = end[kb]; break;
          case kMixed: t.sa[m][kb] = in(77, 182); break;
          case kSub: t.sa[m][kb] = 64; break;
          default: t.sa[m][kb] = in(119, 135); break;
        }
      }
      for (int n = 0; n < kN; ++n) {
        switch (c) {
          case kTiny: t.sb[n][kb] = in(77, 87); break;
          case kHuge: t.sb[n][kb] = in(177, 182); break;
          case kExtreme:
          case kZero: t.sb[n][kb] = uint8_t(254 - end[kb]); break;
          case kMixed: t.sb[n][kb] = in(77, 182); break;
          case kSub: t.sb[n][kb] = 64; break;
          default: t.sb[n][kb] = in(119, 135); break;
        }
      }
    }
    if (c == kZero) {
      for (int m = 0; m < kM; m += 3)
        for (int k = 0; k < kBlock; ++k) t.a[m][k] = 0;  // zero block 0 on rows 0, 3, ...
      for (int n = 0; n < kN; n += 2)
        for (int k = kBlock; k < kK; ++k) t.b[k][n] = 0;  // zero block 1 on even columns
      for (int k = 0; k < kK; ++k) t.a[15][k] = 0;        // row 15 entirely zero
    }
  }
  return tiles;
}

struct Result {
  double worst = 0;
  long exact = 0, total = 0, zero_sums = 0, zero_bad = 0, nonfinite = 0;
};

Result Score(const std::vector<Tile>& tiles, const std::vector<float>& got) {
  Result r;
  for (size_t i = 0; i < tiles.size(); ++i) {
    const Tile& t = tiles[i];
    for (int m = 0; m < kM; ++m) {
      for (int n = 0; n < kN; ++n) {
        double ref = 0, mag = 0;
        for (int k = 0; k < kK; ++k) {
          const int kb = k / kBlock;
          const double p = E2m1(t.a[m][k]) * Ue8m0(t.sa[m][kb]) * E4m3(t.b[k][n]) * Ue8m0(t.sb[n][kb]);
          ref += p;
          mag += std::fabs(p);
        }
        const double d = got[(i * kM * kN) + (m * kN) + n];
        ++r.total;
        if (!std::isfinite(d)) {
          ++r.nonfinite;
          continue;
        }
        if (d == ref) ++r.exact;
        if (mag == 0) {
          ++r.zero_sums;
          if (d != 0) ++r.zero_bad;
          continue;
        }
        r.worst = std::fmax(r.worst, std::fabs(d - ref) / mag);
      }
    }
  }
  return r;
}

Result RunTiles(const std::vector<Tile>& tiles, int layout) {
  Tile* dt = nullptr;
  float* dout = nullptr;
  CHECK(cudaMalloc(&dt, tiles.size() * sizeof(Tile)));
  CHECK(cudaMalloc(&dout, tiles.size() * kM * kN * sizeof(float)));
  CHECK(cudaMemcpy(dt, tiles.data(), tiles.size() * sizeof(Tile), cudaMemcpyHostToDevice));
  TileKernel<<<int(tiles.size()), 32>>>(dt, dout, layout);
  CHECK(cudaGetLastError());
  std::vector<float> got(tiles.size() * kM * kN);
  CHECK(cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK(cudaFree(dt));
  CHECK(cudaFree(dout));
  return Score(tiles, got);
}

// ---- Rate ----

constexpr int kChains = 4, kIters = 16384, kRepeats = 5;

enum Op { kInt8, kMxE2m1E4m3, kF8E4m3, kMxf4, kMxE4m3E4m3, kF16, kOps };
const char* const kOpNames[kOps] = {
    "INT8 m16n8k32 s32", "MXF8F6F4 e2m1 x e4m3 m16n8k32 blockscale", "F8F6F4 e4m3 x e4m3 m16n8k32",
    "MXF4 e2m1 x e2m1 m16n8k64 blockscale", "MXF8F6F4 e4m3 x e4m3 m16n8k32 blockscale",
    "F16 m16n8k16 f32"};
const int kOpK[kOps] = {32, 32, 32, 64, 32, 16};

template <int op>
__device__ __forceinline__ void Mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                    uint32_t sa, uint32_t sb) {
  if constexpr (op == kInt8) {
    int* di = reinterpret_cast<int*>(d);
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(di[0]), "+r"(di[1]), "+r"(di[2]), "+r"(di[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else if constexpr (op == kMxE2m1E4m3) {
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
  } else if constexpr (op == kF8E4m3) {
    asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else if constexpr (op == kMxf4) {
    asm volatile("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
  } else if constexpr (op == kMxE4m3E4m3) {
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
  } else {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
}

template <int op>
__global__ void RateKernel(float* sink, uint32_t seed) {
  // Small finite operands (0x04 is a small code in every 8-bit format and a
  // small E2M1 pair), varied by thread so nothing folds.
  const uint32_t v = 0x04040404u ^ ((threadIdx.x & 1u) * 0x01000000u) ^ (seed & 0x00010000u);
  const uint32_t a[4] = {v, v, v, v};
  const uint32_t b[2] = {v, v};
  const uint32_t sa = 127u, sb = 127u;
  float d[kChains][4] = {};
#pragma unroll 1
  for (int it = 0; it < kIters; ++it) {
#pragma unroll
    for (int c = 0; c < kChains; ++c) Mma<op>(d[c], a, b, sa, sb);
  }
  float s = 0;
  for (int c = 0; c < kChains; ++c) s += d[c][0] + d[c][1] + d[c][2] + d[c][3];
  if (s == 1234.5f) sink[threadIdx.x] = s;  // keeps the chains live
}

template <int op>
void Rate(int sms, float* sink) {
  const int blocks = sms * 8, threads = 128;
  RateKernel<op><<<blocks, threads>>>(sink, 1);  // warm-up
  CHECK(cudaGetLastError());
  cudaEvent_t t0, t1;
  CHECK(cudaEventCreate(&t0));
  CHECK(cudaEventCreate(&t1));
  float ms = 1e30f;  // the fastest of kRepeats launches
  for (int r = 0; r < kRepeats; ++r) {
    CHECK(cudaEventRecord(t0));
    RateKernel<op><<<blocks, threads>>>(sink, 2);
    CHECK(cudaEventRecord(t1));
    CHECK(cudaEventSynchronize(t1));
    float once = 0;
    CHECK(cudaEventElapsedTime(&once, t0, t1));
    ms = once < ms ? once : ms;
  }
  const double mmas = double(blocks) * (threads / 32) * kIters * kChains;
  const double flops = mmas * 2.0 * 16 * 8 * kOpK[op];
  std::printf("rate %-45s %7.1f TFLOP/s-equiv (%.3f ms)\n", kOpNames[op], flops / (ms * 1e-3) / 1e12, ms);
  CHECK(cudaEventDestroy(t0));
  CHECK(cudaEventDestroy(t1));
}

int main() {
  cudaDeviceProp p{};
  CHECK(cudaGetDeviceProperties(&p, 0));
  std::printf("device %s sm_%d%d SMs %d\n", p.name, p.major, p.minor, p.multiProcessorCount);
  std::mt19937 rng(20261106);
  std::printf("numerics: worst |d-ref|/sum|p| per output, 64 tiles of 16x64 x 64x8 (two K blocks), FP64 reference\n");
  const std::vector<Tile> random = Make(kRandom, rng);
  const char* const layouts[4] = {"e2m1 in bits[5:2], scale map ggml(t%2)", "e2m1 in bits[3:0], scale map ggml(t%2)",
                                  "e2m1 in bits[5:2], scale map (t/2)    ", "e2m1 in bits[3:0], scale map (t/2)    "};
  for (int layout = 0; layout < 4; ++layout) {
    const Result r = RunTiles(random, layout);
    std::printf("  layout %s : %.3e (exact %ld/%ld, non-finite %ld)\n", layouts[layout], r.worst, r.exact, r.total,
                r.nonfinite);
  }
  bool ok = true;
  for (int c = 0; c < kCases; ++c) {
    const std::vector<Tile> tiles = c == kRandom ? random : Make(Case(c), rng);
    const Result r = RunTiles(tiles, 0);
    std::printf("  case %-8s : %.3e (exact %ld/%ld, zero sums %ld with %ld nonzero, non-finite %ld)\n", kNames[c],
                r.worst, r.exact, r.total, r.zero_sums, r.zero_bad, r.nonfinite);
    if (c != kSub && (r.zero_bad != 0 || r.nonfinite != 0)) ok = false;
  }
  float* sink = nullptr;
  CHECK(cudaMalloc(&sink, 1024 * sizeof(float)));
  Rate<kInt8>(p.multiProcessorCount, sink);
  Rate<kMxE2m1E4m3>(p.multiProcessorCount, sink);
  Rate<kF8E4m3>(p.multiProcessorCount, sink);
  Rate<kMxf4>(p.multiProcessorCount, sink);
  Rate<kMxE4m3E4m3>(p.multiProcessorCount, sink);
  Rate<kF16>(p.multiProcessorCount, sink);
  CHECK(cudaDeviceSynchronize());
  std::printf("status %s\n", ok ? "ok" : "zero-sum or non-finite outputs outside f32-sub");
  return ok ? 0 : 1;
}
