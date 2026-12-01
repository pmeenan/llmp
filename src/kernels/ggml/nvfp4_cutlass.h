// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The dense NVFP4 products' W4A4 GEMM (nvfp4_cutlass.cu): D[m, n] =
// alpha[m] · Σ_k A[m, k] · B[n, k], A the activations quantized to NVFP4
// (E2M1 codes, an E4M3 scale a 16 values, in CUTLASS's SM1xx scale atoms),
// B a weight's NVFP4 codes and scale atoms (built per call from its split
// scales, llmp_moe.cu SplitScalesToAtoms),
// alpha a row's scale times the weight's tensor scale (F32), D F32. For a
// checkpoint that declared W4A4 (its `input_scale` tensors: D-130's
// carve-out), on sm_121 only.

#ifndef LLMP_KERNELS_GGML_NVFP4_CUTLASS_H_
#define LLMP_KERNELS_GGML_NVFP4_CUTLASS_H_

#include <cstddef>
#include <cstdint>

namespace llmp::kernels::ggml::nvfp4 {

inline constexpr std::uint64_t kBlock = 16;      // values an E4M3 scale covers
inline constexpr std::uint64_t kAtomRows = 128;  // a scale atom's rows

constexpr std::uint64_t PaddedRows(std::uint64_t rows) {
  return (rows + kAtomRows - 1) / kAtomRows * kAtomRows;
}

// The quantized activations of `rows` rows of k values in one buffer:
// codes (k / 2 bytes a row), their scales in atoms (rows padded to whole
// atoms), then alpha (an F32 a padded row), each part 256-byte aligned.
struct RowsLayout {
  std::uint64_t k = 0;
  std::uint64_t rows = 0;
  static constexpr std::uint64_t Align(std::uint64_t b) { return (b + 255) / 256 * 256; }
  static constexpr std::uint64_t codes() { return 0; }
  constexpr std::uint64_t scales() const { return Align(rows * (k / 2)); }
  constexpr std::uint64_t scale_bytes() const { return PaddedRows(rows) * (k / kBlock); }
  constexpr std::uint64_t alpha() const { return scales() + Align(scale_bytes()); }
  constexpr std::uint64_t bytes() const { return alpha() + Align(PaddedRows(rows) * 4); }
};

struct Gemm {
  int m = 0;
  int n = 0;
  int k = 0;
  const void* a = nullptr;         // codes, m rows of k / 2 bytes
  const void* a_scales = nullptr;  // scale atoms of m rows
  const void* b = nullptr;         // codes, n rows of k / 2 bytes
  const void* b_scales = nullptr;  // scale atoms of n rows
  const float* alpha = nullptr;    // m (padded) F32s
  float* d = nullptr;              // m rows of n F32s
  // Device scratch of Scratch(gemm) bytes, 128-byte aligned: CUTLASS's
  // workspace.
  void* scratch = nullptr;
};

bool Available();
std::size_t Scratch(const Gemm& gemm, int sms, int device = 0);
// 0, or CUTLASS's refusal + 1 before anything was queued, or -(status +
// 1) after work was queued.
int Run(const Gemm& gemm, int sms, void* stream, int device = 0);

}  // namespace llmp::kernels::ggml::nvfp4

#endif  // LLMP_KERNELS_GGML_NVFP4_CUTLASS_H_
