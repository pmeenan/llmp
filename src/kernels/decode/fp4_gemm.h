// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Checkpoint-declared W4A4 NVFP4 prefill products on FP4 tensor cores
// (slice NV4P; the decode module's fp4_gemm templates, products.h
// RunFp4Gemm), the NVFP4 counterpart of fp8_gemm.h: a weight of E2M1 codes
// with E4M3 scales a 16 values in CUTLASS's scale atoms and one F32 tensor
// scale, whose checkpoint declares FP4 activations (format::EncodingParams::
// fp4_inputs, ModelOpt's `input_scale`; D-130's carve-out), times its input
// quantized to NVFP4 per row (a row scale max |x| / (6 · 448), then per 16
// values the E4M3 scale GGML's quantize_mmq_nvfp4 searches), summed by
// CUTLASS 4.8.1's SM120 block-scaled tensor-op GEMM with the row scale
// times the tensor scale applied in the epilogue. The arithmetic is
// llmp.nvfp4.gemm.cutlass's (kernels/ggml/nvfp4_cutlass.h), bit for bit.
// sm_121a only (fp4_gemm.cu, fp4_quant.cu); elsewhere Available() is false
// and every call fails.

#ifndef LLMP_KERNELS_DECODE_FP4_GEMM_H_
#define LLMP_KERNELS_DECODE_FP4_GEMM_H_

#include <cstddef>
#include <cstdint>

#include "kernels/decode/fp8_gemm.h"

namespace llmp::kernels::decode::fp4 {

inline constexpr std::uint32_t kBlock = 16;      // values an E4M3 scale covers
inline constexpr std::uint32_t kAtomRows = 128;  // a scale atom's rows
// K a multiple of a scale atom's 64 columns (4 blocks of 16).
inline constexpr std::uint32_t kKMultiple = 64;

constexpr std::uint64_t PaddedRows(std::uint64_t rows) {
  return (rows + kAtomRows - 1) / kAtomRows * kAtomRows;
}
// A scale's byte in the atoms of `blocks` blocks a row (CUTLASS's SM1xx
// block-scaled layout; kernels/ggml/moe_cutlass.h SfOffset).
constexpr std::uint64_t AtomOffset(std::uint64_t row, std::uint64_t block, std::uint64_t blocks) {
  return ((((row / 128) * (blocks / 4)) + (block / 4)) * 512) + ((row % 32) * 16) +
         (((row % 128) / 32) * 4) + (block % 4);
}

// d[t, j] = alpha[t] · Σ_k A[t, k] · B[j, k] [+ c[t, j], in the epilogue,
// one F32 rounding as the product then an add] for t < m, j < n: A m rows of
// k / 2 code bytes and their scale atoms (m padded to whole atoms), B n rows
// of codes and their atoms, alpha m (padded) F32s, d F32 rows of pitch ldd
// (c, when given, F32 rows of pitch ldc, apart from d). k a multiple of 64,
// n of 4 (16-byte rows of F32); every address 16-byte aligned (atoms
// 128-byte), ldd and ldc multiples of 4.
struct Gemm {
  int m = 0, n = 0, k = 0;
  const void* a = nullptr;
  const void* a_scales = nullptr;
  const void* b = nullptr;
  const void* b_scales = nullptr;
  const float* alpha = nullptr;
  void* d = nullptr;
  std::int64_t ldd = 0;
  void* workspace = nullptr;  // Workspace() bytes, or null when that is 0
  const void* c = nullptr;  // the residual added in the epilogue (F32, or BF16 if bf16_c), or none
  std::int64_t ldc = 0;
  bool bf16_out = false;  // when true, d is BF16 (n % 8 == 0, ldd % 8 == 0; c null or bf16_c)
  bool bf16_c = false;    // when true, c is BF16 (n % 8 == 0, ldc % 8 == 0)
  bool relu2 = false;     // when true (plain, c == nullptr), fuse max(d, 0)^2 epilogue
};

bool Available();
// CUTLASS's workspace for a call of these sizes on the current device (0 or
// a multiple of 256), with or without the residual operand c.
std::size_t Workspace(int m, int n, int k, bool residual = false, bool bf16_out = false,
                      bool bf16_c = false, bool relu2 = false);
// Queues the GEMM on `stream` (a cudaStream_t): 0 on success; > 0 refused
// with nothing queued (can_implement); < 0 a failure after queueing began.
int Run(const Gemm& gemm, void* stream);

// The quantized rows (codes, atoms, then a padded row's F32 each) of
// `rows` rows of k values: each part 256-byte aligned from the base.
struct RowsLayout {
  std::uint64_t k = 0;
  std::uint64_t rows = 0;
  static constexpr std::uint64_t Align(std::uint64_t b) { return (b + 255) / 256 * 256; }
  static constexpr std::uint64_t codes() { return 0; }
  constexpr std::uint64_t scales() const { return Align(rows * (k / 2)); }
  constexpr std::uint64_t scale_bytes() const { return PaddedRows(rows) * (k / kBlock); }
  constexpr std::uint64_t row_scales() const { return scales() + Align(scale_bytes()); }
  constexpr std::uint64_t bytes() const { return row_scales() + Align(PaddedRows(rows) * 4); }
};

// codes and atoms of x's rows quantized as llmp.nvfp4.gemm.cutlass
// quantizes them (kernels/ggml/llmp_moe.cu QuantizeDenseRows: its row scale
// s = max |x[t]| / (6 · 448), each 16 values' E4M3 scale searched as GGML's
// quantize_mmq_nvfp4), out[t] = s · *tensor_scale (or s with none), and a
// padded row's out and scales 0, for t < PaddedRows(rows); x rows at pitch
// x_stride floats, 16-byte aligned, k a multiple of 64. Returns a CUDA
// error code (0: queued).
int Quantize(const float* x, std::uint32_t rows, std::uint64_t x_stride, std::uint32_t k,
             const float* tensor_scale, void* codes, void* scales, float* out, void* stream);
// The k from which and to which Quantize reads Plain inputs in one pass
// (fp4_quant.cu QuantizeRowsOnePass, slice nv4bias): measured faster than
// the two-pass kernel at K 17,408 and 28,672 and slower at K 5,120 to 8,192
// (0.80x to 0.93x from 128 rows; docs/experiments/m35-nv4bias). GLU sources
// compute silu/gelu once per element in the one-pass kernel (avoiding
// duplicate activation math across two passes), so they use kGluOnePassMinK.
inline constexpr std::uint32_t kOnePassMinK = 16384;
inline constexpr std::uint32_t kGluOnePassMinK = 512;
inline constexpr std::uint32_t kOnePassMaxK = 32768;
// Quantize of x = glu(gate, up), each value GGML's CUDA GLU's (fp8_gemm.h
// GluQuantize's forms, compiled as GGML compiles them) and never stored.
int GluQuantize(fp8::GluForm form, float limit, float alpha, const float* gate,
                std::uint64_t gate_stride, const float* up, std::uint64_t up_stride,
                std::uint32_t rows, std::uint32_t k, const float* tensor_scale, void* codes,
                void* scales, float* out, void* stream);
// Same as GluQuantize over BF16 gate and up (16-byte aligned, strides in BF16 elements).
int GluQuantizeBf16(fp8::GluForm form, float limit, float alpha, const void* gate,
                    std::uint64_t gate_stride, const void* up, std::uint64_t up_stride,
                    std::uint32_t rows, std::uint32_t k, const float* tensor_scale, void* codes,
                    void* scales, float* out, void* stream);
// Fused rms_norm(x, eps) * weight into Quantize's NVFP4 codes, scale atoms and
// row scales (and optional normed output: F32 when norm_bf16 is false, BF16
// when norm_bf16 is true). Bit-identical to GGML rms_norm_f32 + Quantize for
// k <= kRmsNormMaxK.
inline constexpr std::uint32_t kRmsNormMaxK = 16384;
int RmsNormQuantize(const float* x, std::uint64_t x_stride, const float* weight, float eps,
                    std::uint32_t rows, std::uint32_t k, void* codes, void* scales, float* out,
                    void* normed, bool norm_bf16, void* stream);
// alpha[t] = row_scales[t] · *tensor_scale for t < padded (prepared rows'
// epilogue scales: the same product Quantize forms).
int Alpha(const float* row_scales, const float* tensor_scale, std::uint32_t padded, float* alpha,
          void* stream);

}  // namespace llmp::kernels::decode::fp4

#endif  // LLMP_KERNELS_DECODE_FP4_GEMM_H_
