// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Dedicated benchmark and qualification harness for Humming kernels (D-053, D-085).
// Evaluates Humming against llmpalooza's native baselines across three core cases:
// 1. NVFP4 W4A4 grouped GEMM (against CUTLASS 79d moe_cutlass)
// 2. MXFP4 expert products: W4A8 and W4A4 (against GGML/decode MXFP4)
// 3. W4A16 grouped decode (against llmp.decode.grouped.nvfp4.scale_atoms)

#ifndef LLMP_BENCHMARKS_HUMMING_SCREEN_H_
#define LLMP_BENCHMARKS_HUMMING_SCREEN_H_

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace llmp::bench::humming {

struct NumericalResult {
  double max_abs_err = 0.0;
  double cosine_similarity = 0.0;
  std::uint64_t nan_count = 0;
  std::uint64_t inf_count = 0;
  bool passed = false;
};

struct BenchmarkResult {
  std::string name;
  int m = 0;
  int n = 0;
  int k = 0;
  int experts = 0;
  int top_k = 0;
  double humming_us = 0.0;
  double baseline_us = 0.0;
  bool baseline_measured = false;
  double ratio = 0.0;        // humming / baseline (valid only when baseline_measured)
  double speedup_pct = 0.0;  // ((baseline - humming) / baseline) * 100.0
  bool win_10_pct = false;   // baseline_measured && humming_us <= 0.90 * baseline_us
  NumericalResult accuracy;
};

// Numerical verification against independent CPU FP32 reference
NumericalResult VerifyCase1(int batch_tokens, cudaStream_t stream);
NumericalResult VerifyCase2a(int rows, cudaStream_t stream);
NumericalResult VerifyCase2b(int rows, cudaStream_t stream);
NumericalResult VerifyCase3(int rows, cudaStream_t stream);

// Native GGML MXFP4 grouped expert baseline (Cases 2a W4A8 / 2b W4A4),
// compiled in C++23 host code (humming_screen.cc) and called from
// BenchmarkCase2a / BenchmarkCase2b. Returns average latency in microseconds
// over `bench_iters` iterations (0.0 on failure).
double MeasureGgmlMxfp4BaselineUs(int rows, int k, int n, int experts, int top_k, bool w4a4,
                                  int warmup_iters, int bench_iters);

// Benchmark runs with cold-L2 working set rotation (>= 64 MiB, 128 MiB for Case 1)
BenchmarkResult BenchmarkCase1(int batch_tokens, int warmup_iters, int bench_iters,
                               cudaStream_t stream);
BenchmarkResult BenchmarkCase2a(int rows, int warmup_iters, int bench_iters, cudaStream_t stream);
BenchmarkResult BenchmarkCase2b(int rows, int warmup_iters, int bench_iters, cudaStream_t stream);
BenchmarkResult BenchmarkCase3(int rows, int warmup_iters, int bench_iters, cudaStream_t stream);

}  // namespace llmp::bench::humming

#endif  // LLMP_BENCHMARKS_HUMMING_SCREEN_H_
