// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Slice G4b: the device's tensor-core rate for mma.sync m16n8k16 with F16
// operands, accumulating in F16 against F32. Every warp runs independent
// accumulator chains (enough to fill the pipe), so the time is the issue
// rate. Prints one JSON line per accumulator type.
// docs/experiments/m35-g4-fa-accumulation/README.md (G4b).
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kChains = 8;
constexpr int kIterations = 4096;
constexpr int kBlocks = 48 * 16;
constexpr int kThreads = 256;

__global__ void MmaF16(std::uint32_t* out, std::uint32_t seed) {
  std::uint32_t a[4] = {seed, seed ^ 1U, seed ^ 2U, seed ^ 3U};
  std::uint32_t b[2] = {seed ^ 4U, seed ^ 5U};
  std::uint32_t c[kChains][2] = {};
  for (int i = 0; i < kIterations; ++i) {
#pragma unroll
    for (int k = 0; k < kChains; ++k) {
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, "
          "{%0, %1};"
          : "+r"(c[k][0]), "+r"(c[k][1])
          : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
  }
  std::uint32_t sum = 0;
#pragma unroll
  for (int k = 0; k < kChains; ++k) sum ^= c[k][0] ^ c[k][1];
  out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

__global__ void MmaF32(std::uint32_t* out, std::uint32_t seed) {
  std::uint32_t a[4] = {seed, seed ^ 1U, seed ^ 2U, seed ^ 3U};
  std::uint32_t b[2] = {seed ^ 4U, seed ^ 5U};
  float c[kChains][4] = {};
  for (int i = 0; i < kIterations; ++i) {
#pragma unroll
    for (int k = 0; k < kChains; ++k) {
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
          "{%8, %9}, {%0, %1, %2, %3};"
          : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
          : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
  }
  std::uint32_t sum = 0;
#pragma unroll
  for (int k = 0; k < kChains; ++k)
    sum ^= __float_as_uint(c[k][0]) ^ __float_as_uint(c[k][1]) ^ __float_as_uint(c[k][2]) ^
           __float_as_uint(c[k][3]);
  out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

void Check(cudaError_t e) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "mma_accum_rate: %s\n", cudaGetErrorString(e));
    std::exit(1);
  }
}

template <typename Kernel>
float Time(Kernel kernel) {
  std::uint32_t* out = nullptr;
  Check(cudaMalloc(&out, sizeof(std::uint32_t) * kBlocks * kThreads));
  cudaEvent_t start, stop;
  Check(cudaEventCreate(&start));
  Check(cudaEventCreate(&stop));
  kernel<<<kBlocks, kThreads>>>(out, 0x3c003c00U);  // warm-up; 1.0 halves
  Check(cudaDeviceSynchronize());
  float best = 1e30F;
  for (int r = 0; r < 5; ++r) {
    Check(cudaEventRecord(start));
    kernel<<<kBlocks, kThreads>>>(out, 0x3c003c00U);
    Check(cudaEventRecord(stop));
    Check(cudaEventSynchronize(stop));
    float ms = 0;
    Check(cudaEventElapsedTime(&ms, start, stop));
    best = ms < best ? ms : best;
  }
  Check(cudaFree(out));
  return best;
}

}  // namespace

int main() {
  const double flops = 2.0 * 16 * 8 * 16 * kChains * double(kIterations) * kBlocks * kThreads / 32;
  const float f16 = Time(MmaF16);
  const float f32 = Time(MmaF32);
  std::printf("{\"accumulate\":\"f16\",\"ms\":%.3f,\"tflops\":%.1f}\n", f16, flops / f16 / 1e9);
  std::printf("{\"accumulate\":\"f32\",\"ms\":%.3f,\"tflops\":%.1f}\n", f32, flops / f32 / 1e9);
  std::printf("{\"f32_over_f16\":%.3f}\n", f32 / f16);
  return 0;
}
