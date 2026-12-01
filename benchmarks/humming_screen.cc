// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "humming_screen.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include "base/bytes.h"
#include "ggml.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate_ext.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

namespace llmp::bench::humming {

double MeasureGgmlMxfp4BaselineUs(int rows, int k, int n, int experts, int top_k, bool w4a4,
                                  int warmup_iters, int bench_iters) {
  namespace kg = llmp::kernels::ggml;
  using llmp::base::Bytes;

  auto exec_res = llmp::providers::cuda::OpenDeviceExecution(0);
  if (!exec_res) {
    std::cerr << "GGML MXFP4 baseline: OpenDeviceExecution failed\n";
    return 0.0;
  }
  auto execution = std::move(*exec_res);
  auto stream_res = execution->CreateStream();
  if (!stream_res) {
    std::cerr << "GGML MXFP4 baseline: CreateStream failed\n";
    return 0.0;
  }
  const auto stream_id = *stream_res;
  auto sub_res = execution->Submission(stream_id);
  if (!sub_res) {
    std::cerr << "GGML MXFP4 baseline: Submission failed\n";
    (void)execution->DestroyStream(stream_id);
    return 0.0;
  }
  auto* native_stream = static_cast<cudaStream_t>(sub_res->handle);

  constexpr std::size_t kScratchBytes = std::size_t{256} << 20U;
  void* d_scratch = nullptr;
  if (cudaMalloc(&d_scratch, kScratchBytes) != cudaSuccess) {
    std::cerr << "GGML MXFP4 baseline: scratch allocation failed\n";
    (void)execution->DestroyStream(stream_id);
    return 0.0;
  }

  auto launch_res = kg::LaunchContext::Create(
      0, *execution, stream_id,
      {.base = reinterpret_cast<std::uintptr_t>(d_scratch), .size = Bytes(kScratchBytes)});
  if (!launch_res) {
    std::cerr << "GGML MXFP4 baseline: LaunchContext::Create failed: " << launch_res.error().detail
              << "\n";
    cudaFree(d_scratch);
    (void)execution->DestroyStream(stream_id);
    return 0.0;
  }
  auto launch = std::move(*launch_res);

  // Build finite MXFP4 weights [k, n, experts] with 1 MiB tail padding for tile loads.
  const std::size_t row_bytes = ggml_row_size(GGML_TYPE_MXFP4, k);
  const std::size_t total_rows = static_cast<std::size_t>(n) * static_cast<std::size_t>(experts);
  std::vector<float> f32_row(static_cast<std::size_t>(k), 1.0f);
  std::vector<std::uint8_t> one_qrow(row_bytes, 0);
  if (ggml_quantize_chunk(GGML_TYPE_MXFP4, f32_row.data(), one_qrow.data(), 0, 1, k, nullptr) !=
      row_bytes) {
    std::cerr << "GGML MXFP4 baseline: ggml_quantize_chunk failed\n";
    launch.reset();
    cudaFree(d_scratch);
    (void)execution->DestroyStream(stream_id);
    return 0.0;
  }
  std::vector<std::uint8_t> h_weights(row_bytes * total_rows);
  for (std::size_t r = 0; r < total_rows; ++r) {
    std::memcpy(h_weights.data() + r * row_bytes, one_qrow.data(), row_bytes);
  }

  const std::size_t w_alloc = h_weights.size() + (std::size_t{1} << 20U);
  void* d_w = nullptr;
  cudaMalloc(&d_w, w_alloc);
  cudaMemsetAsync(d_w, 0, w_alloc, native_stream);
  cudaMemcpyAsync(d_w, h_weights.data(), h_weights.size(), cudaMemcpyHostToDevice, native_stream);

  // Cold-L2 working-set rotation pool (>= 64 MiB) for inputs and outputs.
  const std::size_t x_elems =
      static_cast<std::size_t>(k) * static_cast<std::size_t>(top_k) * static_cast<std::size_t>(rows);
  const std::size_t dst_elems =
      static_cast<std::size_t>(n) * static_cast<std::size_t>(top_k) * static_cast<std::size_t>(rows);
  const std::size_t x_bytes = ((x_elems * sizeof(float)) + 255U) & ~std::size_t{255U};
  const std::size_t dst_bytes = ((dst_elems * sizeof(float)) + 255U) & ~std::size_t{255U};
  const std::size_t set_bytes = x_bytes + dst_bytes;
  constexpr std::size_t kPoolTargetBytes = 64ULL * 1024ULL * 1024ULL;
  const int num_slots =
      std::max(2, static_cast<int>(kPoolTargetBytes / std::max<std::size_t>(set_bytes, 1024U)));

  void* d_x_pool = nullptr;
  void* d_dst_pool = nullptr;
  cudaMalloc(&d_x_pool, static_cast<std::size_t>(num_slots) * x_bytes);
  cudaMalloc(&d_dst_pool, static_cast<std::size_t>(num_slots) * dst_bytes);
  std::vector<float> h_x(x_elems, 1.0f);
  for (int s = 0; s < num_slots; ++s) {
    cudaMemcpyAsync(static_cast<char*>(d_x_pool) + static_cast<std::size_t>(s) * x_bytes,
                    h_x.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice, native_stream);
  }
  cudaMemsetAsync(d_dst_pool, 0, static_cast<std::size_t>(num_slots) * dst_bytes, native_stream);

  // Expert IDs [top_k, rows]: distinct experts per token, spread across [0, experts).
  std::vector<std::int32_t> h_ids(static_cast<std::size_t>(top_k) * static_cast<std::size_t>(rows));
  for (int t = 0; t < rows; ++t) {
    for (int s = 0; s < top_k; ++s) {
      h_ids[static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(s)] = (t * top_k + s) % experts;
    }
  }
  std::int32_t* d_ids = nullptr;
  cudaMalloc(&d_ids, h_ids.size() * sizeof(std::int32_t));
  cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                  native_stream);

  auto arena_res = kg::TensorArena::Create(64);
  if (!arena_res) {
    std::cerr << "GGML MXFP4 baseline: TensorArena::Create failed\n";
    cudaFree(d_ids);
    cudaFree(d_dst_pool);
    cudaFree(d_x_pool);
    cudaFree(d_w);
    launch.reset();
    cudaFree(d_scratch);
    (void)execution->DestroyStream(stream_id);
    return 0.0;
  }
  auto arena = std::move(*arena_res);
  ggml_context* c = arena.context();
  ggml_tensor* wt = ggml_new_tensor_3d(c, GGML_TYPE_MXFP4, k, n, experts);
  kg::TensorArena::Bind(wt, reinterpret_cast<std::uintptr_t>(d_w));
  kg::MarkRowPaddingReadable(wt);
  ggml_tensor* xt = ggml_new_tensor_3d(c, GGML_TYPE_F32, k, top_k, rows);
  ggml_tensor* idt = ggml_new_tensor_2d(c, GGML_TYPE_I32, top_k, rows);
  kg::TensorArena::Bind(xt, reinterpret_cast<std::uintptr_t>(d_x_pool));
  kg::TensorArena::Bind(idt, reinterpret_cast<std::uintptr_t>(d_ids));
  ggml_tensor* node = ggml_mul_mat_id(c, wt, xt, idt);
  kg::TensorArena::Bind(node, reinterpret_cast<std::uintptr_t>(d_dst_pool));
  const ggml_prec prec = w4a4 ? GGML_PREC_Q4 : GGML_PREC_F8;
  if (!ggml_prec_set_src(node, prec, 1)) {
    std::cerr << "GGML MXFP4 baseline: ggml_prec_set_src failed\n";
    cudaFree(d_ids);
    cudaFree(d_dst_pool);
    cudaFree(d_x_pool);
    cudaFree(d_w);
    launch.reset();
    cudaFree(d_scratch);
    (void)execution->DestroyStream(stream_id);
    return 0.0;
  }

  auto path = kg::SelectMulMatQ(*launch, node);
  if (!path) {
    std::cerr << "GGML MXFP4 baseline: SelectMulMatQ failed: " << path.error().detail << "\n";
    cudaFree(d_ids);
    cudaFree(d_dst_pool);
    cudaFree(d_x_pool);
    cudaFree(d_w);
    launch.reset();
    cudaFree(d_scratch);
    (void)execution->DestroyStream(stream_id);
    return 0.0;
  }
  const bool use_vec = (*path == kg::QuantMulMatPath::kVector);

  auto run_once = [&](std::size_t slot) -> bool {
    kg::TensorArena::Bind(xt, reinterpret_cast<std::uintptr_t>(static_cast<char*>(d_x_pool) +
                                                               slot * x_bytes));
    kg::TensorArena::Bind(node, reinterpret_cast<std::uintptr_t>(static_cast<char*>(d_dst_pool) +
                                                                 slot * dst_bytes));
    auto st = use_vec ? kg::MulMatVecQ(*launch, node) : kg::MulMatQ(*launch, node);
    if (!st) {
      std::cerr << "GGML MXFP4 baseline: launch failed: " << st.error().detail << "\n";
      return false;
    }
    return true;
  };

  bool ok = true;
  for (int i = 0; i < warmup_iters && ok; ++i) {
    ok = run_once(static_cast<std::size_t>(i % num_slots));
  }
  cudaStreamSynchronize(native_stream);

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  float total_ms = 0.0f;
  for (int i = 0; i < bench_iters && ok; ++i) {
    const std::size_t slot = static_cast<std::size_t>(i % num_slots);
    cudaEventRecord(start, native_stream);
    ok = run_once(slot);
    cudaEventRecord(stop, native_stream);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    total_ms += ms;
  }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaStreamSynchronize(native_stream);
  launch.reset();
  cudaFree(d_ids);
  cudaFree(d_dst_pool);
  cudaFree(d_x_pool);
  cudaFree(d_w);
  cudaFree(d_scratch);
  (void)execution->DestroyStream(stream_id);

  return ok ? (static_cast<double>(total_ms) / static_cast<double>(bench_iters)) * 1000.0 : 0.0;
}

}  // namespace llmp::bench::humming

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
