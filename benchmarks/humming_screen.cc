// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "humming_screen.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct CliOptions {
  int batch_tokens = -1;
  int rows = -1;
  int warmup_iters = 10;
  int bench_iters = 50;
  bool verify_only = false;
};

void PrintUsage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "Options:\n"
            << "  --batch-tokens=N   Token count for Case 1 (default: run 128, 512, 2048)\n"
            << "  --rows=N           Row count for Cases 2a, 2b, 3 (default: run sweeps)\n"
            << "  --warmup=N         Number of warmup iterations (default: 10)\n"
            << "  --bench=N          Number of benchmark iterations (default: 50)\n"
            << "  --verify-only      Run accuracy checks only, skip benchmark sweeps\n"
            << "  -h, --help         Print this help message\n";
}

bool ParseArgs(int argc, char** argv, CliOptions* opts) {
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0]);
      std::exit(0);
    } else if (arg == "--verify-only") {
      opts->verify_only = true;
    } else if (arg.starts_with("--batch-tokens=")) {
      opts->batch_tokens = std::atoi(arg.substr(15).data());
    } else if (arg.starts_with("--rows=")) {
      opts->rows = std::atoi(arg.substr(7).data());
    } else if (arg.starts_with("--warmup=")) {
      opts->warmup_iters = std::atoi(arg.substr(9).data());
    } else if (arg.starts_with("--bench=")) {
      opts->bench_iters = std::atoi(arg.substr(8).data());
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      PrintUsage(argv[0]);
      return false;
    }
  }
  return true;
}

std::string FormatDecision(double speedup_pct) {
  if (speedup_pct >= 10.0) {
    return "Adopt (win >= 10%)";
  }
  if (speedup_pct > 0.0) {
    return "Reject (win < 10%)";
  }
  return "Reject (deficit)";
}

}  // namespace

int main(int argc, char** argv) {
  CliOptions opts;
  if (!ParseArgs(argc, argv, &opts)) {
    return 1;
  }

  int device_count = 0;
  cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err != cudaSuccess || device_count == 0) {
    std::cerr << "llmp_humming_screen: No CUDA device found: " << cudaGetErrorString(err) << "\n";
    return 1;
  }

  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  std::cout << "# Humming Qualification Screen (D-053, D-085)\n";
  std::cout << "Device: " << prop.name << " (sm_" << prop.major << prop.minor << ", "
            << prop.multiProcessorCount << " SMs)\n\n";

  cudaStream_t stream = nullptr;
  cudaStreamCreate(&stream);

  std::cout << "## 1. Numerical Verification against CPU FP32 Reference\n\n";
  std::cout << "| Screen Case | Status | Max Abs Err | Cosine Sim | NaNs | Infs |\n";
  std::cout << "| --- | --- | --- | --- | --- | --- |\n";

  bool all_passed = true;

  // Case 1: NVFP4 W4A4 Grouped GEMM
  {
    const int tokens = (opts.batch_tokens > 0) ? opts.batch_tokens : 128;
    auto num = llmp::bench::humming::VerifyCase1(tokens, stream);
    std::cout << "| Case 1: NVFP4 W4A4 Grouped GEMM (batch=" << tokens << ") | "
              << (num.passed ? "PASS" : "FAIL") << " | " << std::scientific << std::setprecision(4)
              << num.max_abs_err << " | " << std::fixed << std::setprecision(5)
              << num.cosine_similarity << " | " << num.nan_count << " | " << num.inf_count
              << " |\n";
    if (!num.passed) all_passed = false;
  }

  // Case 2a: MXFP4 W4A8 Expert Product
  {
    const int r = (opts.rows > 0) ? opts.rows : 4;
    auto num = llmp::bench::humming::VerifyCase2a(r, stream);
    std::cout << "| Case 2a: MXFP4 W4A8 Product (rows=" << r << ") | "
              << (num.passed ? "PASS" : "FAIL") << " | " << std::scientific << std::setprecision(4)
              << num.max_abs_err << " | " << std::fixed << std::setprecision(5)
              << num.cosine_similarity << " | " << num.nan_count << " | " << num.inf_count
              << " |\n";
    if (!num.passed) all_passed = false;
  }

  // Case 2b: MXFP4 W4A4 Expert Product
  {
    const int r = (opts.rows > 0) ? opts.rows : 4;
    auto num = llmp::bench::humming::VerifyCase2b(r, stream);
    std::cout << "| Case 2b: MXFP4 W4A4 Product (rows=" << r << ") | "
              << (num.passed ? "PASS" : "FAIL") << " | " << std::scientific << std::setprecision(4)
              << num.max_abs_err << " | " << std::fixed << std::setprecision(5)
              << num.cosine_similarity << " | " << num.nan_count << " | " << num.inf_count
              << " |\n";
    if (!num.passed) all_passed = false;
  }

  // Case 3: W4A16 Grouped Decode
  {
    const int r = (opts.rows > 0) ? opts.rows : 4;
    auto num = llmp::bench::humming::VerifyCase3(r, stream);
    std::cout << "| Case 3: W4A16 Grouped Decode (rows=" << r << ") | "
              << (num.passed ? "PASS" : "FAIL") << " | " << std::scientific << std::setprecision(4)
              << num.max_abs_err << " | " << std::fixed << std::setprecision(5)
              << num.cosine_similarity << " | " << num.nan_count << " | " << num.inf_count
              << " |\n";
    if (!num.passed) all_passed = false;
  }

  std::cout << "\n";
  if (!all_passed) {
    std::cerr << "FATAL: One or more numerical verifications failed!\n";
    cudaStreamDestroy(stream);
    return 1;
  }

  if (opts.verify_only) {
    std::cout << "Verification only requested. All cases PASSED.\n";
    cudaStreamDestroy(stream);
    return 0;
  }

  std::cout << "## 2. Benchmark Sweeps & D-085 Comparison\n\n";
  std::cout << "| Case | Shape (M, N, K, E, top_k) | Humming (us) | Baseline (us) | Ratio | "
               "Speedup % | D-085 Decision |\n";
  std::cout << "| --- | --- | --- | --- | --- | --- | --- |\n";

  std::vector<llmp::bench::humming::BenchmarkResult> results;

  // Case 1 Sweeps
  std::vector<int> case1_tokens = {128, 512, 2048};
  if (opts.batch_tokens > 0) {
    case1_tokens = {opts.batch_tokens};
  }
  for (int tokens : case1_tokens) {
    auto res =
        llmp::bench::humming::BenchmarkCase1(tokens, opts.warmup_iters, opts.bench_iters, stream);
    results.push_back(res);
  }

  // Case 2a Sweeps
  std::vector<int> case2a_rows = {1, 4, 8, 16};
  if (opts.rows > 0) {
    case2a_rows = {opts.rows};
  }
  for (int r : case2a_rows) {
    auto res =
        llmp::bench::humming::BenchmarkCase2a(r, opts.warmup_iters, opts.bench_iters, stream);
    results.push_back(res);
  }

  // Case 2b Sweeps
  std::vector<int> case2b_rows = {1, 4, 8, 16};
  if (opts.rows > 0) {
    case2b_rows = {opts.rows};
  }
  for (int r : case2b_rows) {
    auto res =
        llmp::bench::humming::BenchmarkCase2b(r, opts.warmup_iters, opts.bench_iters, stream);
    results.push_back(res);
  }

  // Case 3 Sweeps
  std::vector<int> case3_rows = {1, 2, 4, 8, 16};
  if (opts.rows > 0) {
    case3_rows = {opts.rows};
  }
  for (int r : case3_rows) {
    auto res = llmp::bench::humming::BenchmarkCase3(r, opts.warmup_iters, opts.bench_iters, stream);
    results.push_back(res);
  }

  bool any_adopt = false;
  bool any_unmeasured = false;
  for (const auto& r : results) {
    char shape_buf[128];
    std::snprintf(shape_buf, sizeof(shape_buf), "M=%d, N=%d, K=%d, E=%d, top_%d", r.m, r.n, r.k,
                  r.experts, r.top_k);

    if (!r.baseline_measured) {
      any_unmeasured = true;
      std::cout << "| " << r.name << " | " << shape_buf << " | " << std::fixed
                << std::setprecision(1) << r.humming_us
                << " | unmeasured | — | — | Unmeasured (no baseline run) |\n";
      continue;
    }

    std::string decision = FormatDecision(r.speedup_pct);
    if (r.speedup_pct >= 10.0) any_adopt = true;

    std::cout << "| " << r.name << " | " << shape_buf << " | " << std::fixed << std::setprecision(1)
              << r.humming_us << " | " << r.baseline_us << " | " << std::setprecision(3) << r.ratio
              << " | " << std::showpos << std::setprecision(1) << r.speedup_pct << "%"
              << std::noshowpos << " | " << decision << " |\n";
  }

  std::cout << "\n## 3. D-085 Screening Conclusion\n\n";
  if (any_adopt) {
    std::cout
        << "**Result:** Humming met the >= 10.0% speedup threshold on at least one measured "
           "configuration. "
        << "Per D-085, this warrants follow-up model-level A/B qualification.\n";
  } else if (any_unmeasured) {
    std::cout
        << "**Result:** Humming did not meet the >= 10.0% speedup threshold on any measured "
           "comparison on GB10 (`sm_121a`). Cases without an executed native baseline remain "
           "unmeasured and open for M3.7.\n";
  } else {
    std::cout
        << "**Result:** Humming did not meet the >= 10.0% speedup threshold on any screened "
           "operator "
        << "on GB10 (`sm_121a`). Under D-085 and `docs/plan.md` line 1818, Humming is rejected "
        << "and will not be integrated into `src/kernels/`.\n";
  }

  cudaStreamDestroy(stream);
  return 0;
}
