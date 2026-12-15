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

// d[t, j] = Σ_k (a[t, k] · sa[k / 128, t]) (b[j, k] · sb[j / gn, k / 128])
// [+ c[t, j], in the epilogue, one F32 rounding: XM4] for t < m, j < n: a row-major E4M3 [m, k], sa
// F32 [k / 128, m] (m contiguous), b row-major E4M3 [n, k], sb F32 [n / gn, k / 128] (k / 128
// contiguous, where gn = 128 when n % 128 == 0 else 16), d F32 or BF16 rows of pitch ldd (c, when
// given, F32 rows of pitch ldc, apart from d). k is a multiple of 128 and n a multiple of 16; every
// address is 16-byte aligned and ldd and ldc multiples of 4 (8 for BF16).
struct Gemm {
  int m = 0, n = 0, k = 0;
  const void* a = nullptr;
  const float* a_scales = nullptr;
  const void* b = nullptr;
  const float* b_scales = nullptr;
  void* d = nullptr;
  std::int64_t ldd = 0;
  void* workspace = nullptr;  // Workspace() bytes, or null when that is 0
  const float* c = nullptr;   // the residual added in the epilogue, or none
  std::int64_t ldc = 0;
  // The CUTLASS tile's rows: 0 takes TileRows' measured choice; 64 (the
  // ping-pong tile) or 128 (the cooperative one) force it (benchmarks,
  // tests). Either tile gives the same bits (fp8_gemm.cu).
  int tile_m = 0;
  // CUTLASS's tile swizzle: 0 takes the measured choice (SwizzleOf in
  // fp8_gemm.cu); 1 (none), 2, 4 or 8 force it (benchmarks). The swizzle
  // only orders the tiles: bits are the same.
  int swizzle = 0;
  bool bf16_out = false;  // when true, d is BF16 (n % 8 == 0, ldd % 8 == 0, c == nullptr)
};

// The tile rows a call of these sizes runs with when tile_m is 0, on the
// current device.
int TileRows(int m, int n, int k);

bool Available();
// The CUTLASS workspace a call of these sizes takes on the current device
// (0 or a multiple of 256), with or without the residual operand c.
std::size_t Workspace(int m, int n, int k, bool residual = false, int tile_m = 0,
                      bool bf16_out = false);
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
// Same as Quantize over BF16 rows (16-byte aligned, x_stride in BF16 elements,
// multiple of 8).
int QuantizeBf16(const void* x, std::uint32_t rows, std::uint64_t x_stride, std::uint32_t k,
                 void* codes, float* scales, void* stream);

// NV4P: a per-tensor-scaled weight's block grid (ModelOpt FP8: one scale a
// projection of `per` rows, the whole of K) as the GEMM reads one:
// grid[g, c] = scales[(first + scale_gran_n * g) / per] for g < grid_rows,
// c < grid_cols (K / 128), the same value in every block of a projection, so
// the GEMM's sums are those of the block grid such a weight describes.
// Returns a CUDA error code (0: queued).
int FillScaleGrid(const float* scales, std::uint64_t per, std::uint64_t first,
                  std::uint32_t grid_rows, std::uint32_t grid_cols, float* grid, void* stream,
                  std::uint32_t scale_gran_n = kGroup);

// XM4 (fp8_glu.cu): Quantize's codes and scales of x = glu(gate, up), each
// value computed as GGML's CUDA GLU computes it (unary.cu/unary.cuh,
// -use_fast_math) and never stored: the same bits as GGML's GLU into an F32
// tensor, then Quantize. The forms are ir::GluKind's, in its order
// (products.cc checks). Gate and up rows at their pitches in floats,
// 16-byte aligned.
enum class GluForm : std::uint8_t {
  kSwiGlu = 0,
  kGeGluErf = 1,
  kGeGluTanh = 2,
  kSwiGluClamp = 3,
  kSwiGluOai = 4,
  kSwiGluSoftcap = 5,
  kSigmoidMul = 6,
};
// For kSwiGluSoftcap, `limit` carries gate_cap and `alpha` carries up_cap.
int GluQuantize(GluForm form, float limit, float alpha, const float* gate,
                std::uint64_t gate_stride, const float* up, std::uint64_t up_stride,
                std::uint32_t rows, std::uint32_t k, void* codes, float* scales, void* stream,
                std::uint32_t gate_head_dim = 0, std::uint64_t gate_head_stride = 0);
// Same as GluQuantize over BF16 gate and up (16-byte aligned, strides in BF16
// elements, multiples of 8).
int GluQuantizeBf16(GluForm form, float limit, float alpha, const void* gate,
                    std::uint64_t gate_stride, const void* up, std::uint64_t up_stride,
                    std::uint32_t rows, std::uint32_t k, void* codes, float* scales, void* stream);

// Fused rms_norm(x, eps) * weight into Quantize's E4M3 codes and scales (and,
// when normed is non-null, the normed rows [k, rows] contiguous in BF16 when
// norm_bf16 is true, else F32). Reduces each row in GGML's rms_norm_f32
// float4/scalar order (-use_fast_math) so the codes, scales and normed rows are
// bit-identical to rms_norm_f32 + Quantize (+ ToBf16).
int RmsNormQuantize(const float* x, std::uint64_t x_stride, const float* weight, float eps,
                    std::uint32_t rows, std::uint32_t k, void* codes, float* scales, void* normed,
                    bool norm_bf16, void* stream);

// Fused rms_norm(x, eps) * weight -> E4M3 codes/scales + two small BF16
// linear projections y0 = normed_bf16 @ w0^T, y1 = normed_bf16 @ w1^T without
// materializing normed_bf16 in global memory. Requires k % 128 == 0,
// n0 > 0, n1 > 0, n0 % 8 == 0, n1 % 8 == 0, n0 + n1 <= 128, and SM >= 80.
int RmsNormQuantizeBf16Projs(const float* x, std::uint64_t x_stride, const float* weight, float eps,
                             std::uint32_t rows, std::uint32_t k, void* codes, float* scales,
                             const void* w0, std::uint32_t n0, const void* w1, std::uint32_t n1,
                             float* y0, float* y1, void* stream);

}  // namespace llmp::kernels::decode::fp8

#endif  // LLMP_KERNELS_DECODE_FP8_GEMM_H_
