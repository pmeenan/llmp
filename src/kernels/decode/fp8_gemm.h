// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Block-FP8 prefill products on FP8 tensor cores (slice FP8P; the decode
// module's fp8_gemm template, products.h RunFp8Gemm): a weight of E4M3
// codes with F32 128 x 128 block scales whose checkpoint declares FP8
// activations (format::EncodingParams::fp8_inputs, HF FineGrainedFP8's
// `activation_scheme: dynamic`) times its input quantized as the checkpoint
// defines it, per row and 128-value group to E4M3 with one F32 scale
// (max |x| / 448), summed by CUTLASS 4.8.1's SM120 blockwise-scaled
// tensor-op GEMM, which applies both operands' scales per 128-deep K block
// in F32. sm_121a only (fp8_gemm.cu); elsewhere Available() is false and
// every call fails.

#ifndef LLMP_KERNELS_DECODE_FP8_GEMM_H_
#define LLMP_KERNELS_DECODE_FP8_GEMM_H_

#include <cstddef>
#include <cstdint>

namespace llmp::kernels::decode::fp8 {

// The values a scale covers along K, and along N of the weight.
inline constexpr std::uint32_t kGroup = 128;

// d[t, j] = Σ_k (a[t, k] · sa[k / 128, t]) (b[j, k] · sb[j / 128, k / 128])
// for t < m, j < n: a row-major E4M3 [m, k], sa F32 [k / 128, m] (m
// contiguous), b row-major E4M3 [n, k], sb F32 [n / 128, k / 128] (k / 128
// contiguous), d F32 rows of pitch ldd. k and n are multiples of 128; every
// address is 16-byte aligned and ldd a multiple of 4.
struct Gemm {
  int m = 0, n = 0, k = 0;
  const void* a = nullptr;
  const float* a_scales = nullptr;
  const void* b = nullptr;
  const float* b_scales = nullptr;
  float* d = nullptr;
  std::int64_t ldd = 0;
  void* workspace = nullptr;  // Workspace() bytes, or null when that is 0
};

bool Available();
// The CUTLASS workspace a call of these sizes takes on the current device
// (0 or a multiple of 256).
std::size_t Workspace(int m, int n, int k);
// Queues the GEMM on `stream` (a cudaStream_t): 0 on success; > 0 refused
// with nothing queued (can_implement); < 0 a failure after queueing began.
int Run(const Gemm& gemm, void* stream);

// codes[t, i] = E4M3(x[t, i] / s) and scales[i / 128, t] = s =
// max(max |x[t, g]|, 1e-10) / 448 over the row's group g of 128 values
// (satfinite rounding to nearest even), for t < rows, i < k (a multiple
// of 128); x rows at pitch x_stride floats, 16-byte aligned. Returns a CUDA
// error code (0: queued).
int Quantize(const float* x, std::uint32_t rows, std::uint64_t x_stride, std::uint32_t k,
             void* codes, float* scales, void* stream);

}  // namespace llmp::kernels::decode::fp8

#endif  // LLMP_KERNELS_DECODE_FP8_GEMM_H_
