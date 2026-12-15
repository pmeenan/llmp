// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Dense EXL3 MXFP8 reconstruction + block-scaled tensor-core GEMM
// (mxfp8_recon.cu):
//   1. Quantize X [m, k] (F16 or F32) once to MXFP8 RowsLayout (E4M3 codes +
//      swizzled E8M0 scales) in `x_mxfp8` scratch.
//   2. For each column slice of W [k, n]:
//      - `reconstruct_had_mxfp8_kernel` reconstructs the rotated EXL3 tile
//        (suh * H * W_q * H * svh) in registers/shared memory and quantizes
//        each 32-K segment directly to MXFP8 E4M3 codes [columns, k] +
//        swizzled E8M0 scales in `w_mxfp8` scratch (1.03125 B/weight vs
//        2.0 B/weight for F16 reconstruction).
//      - `device::mxfp8::Run` computes Y[:, column..column+columns) =
//        X_mxfp8 * W_mxfp8^T in F16 or F32 on block-scaled tensor cores.
//
// Gated strictly on queried device capabilities (execution::kHwFp8 |
// execution::kBlockScaledMma) and device::mxfp8::Available(). This header
// holds no CUDA or CUTLASS types.

#ifndef LLMP_KERNELS_EXL3_MXFP8_RECON_H_
#define LLMP_KERNELS_EXL3_MXFP8_RECON_H_

#include <cstdint>
#include <expected>

#include "kernels/exl3/validate.h"

namespace llmp::kernels::exl3 {

// True when this build's block-scaled MXFP8 CUTLASS kernels include a compiled
// image compatible with compute capability `arch`.
bool CompiledForBlockScaledMma(std::uint32_t arch);

// True when the device supports hardware FP8 + block-scaled MMA, the active
// CUDA device has a compatible compiled CUTLASS MXFP8 kernel image, and (when
// `arch != 0`) the build contains a CUTLASS MXFP8 image compatible with `arch`.
bool DenseMxfp8Supported(std::uint32_t device_features, std::uint32_t arch = 0);

// Scratch bytes for quantized input X [m, k] in device::mxfp8::RowsLayout.
std::uint64_t DenseMxfp8InputScratchBytes(int m, int k);

// Scratch bytes for one reconstructed MXFP8 weight slice [columns, k]
// (256-byte aligned E4M3 codes followed by swizzled E8M0 scales).
std::uint64_t DenseMxfp8WeightScratchBytes(int columns, int k);

// CUTLASS workspace bytes required for the largest slice of an [m, n, k]
// dense MXFP8 product on `device` with `sms` SMs.
std::uint64_t DenseMxfp8WorkspaceBytes(int m, int n, int k, Output output, int sms, int device = 0);

struct DenseMxfp8Operands {
  Weights weights;
  std::uint64_t x = 0;        // [m, k] F16 (or F32 when x_is_f32)
  std::uint64_t x_mxfp8 = 0;  // >= DenseMxfp8InputScratchBytes(m, k), 256-byte aligned
  std::uint64_t w_mxfp8 = 0;  // >= DenseMxfp8WeightScratchBytes(min(n, 32768), k), 256-byte aligned
  std::uint64_t y = 0;        // [m, n] F16 or F32
  std::uint64_t workspace = 0;  // CUTLASS workspace, 256-byte aligned (0 if workspace_bytes == 0)
  std::uint64_t workspace_bytes = 0;
  Output output = Output::kF16;
  int m = 0;
  bool x_is_f32 = false;             // false: F16 input; true: F32 input
  bool x_already_quantized = false;  // true: x_mxfp8 already holds quantized X
};

// Host-side operand, alignment, scratch-size, and disjointness checks for
// DenseMxfp8Operands (honoring DenseMxfp8InputScratchBytes(m, k) and verifying
// x_mxfp8, w_mxfp8, workspace, x, y, and weights are mutually disjoint).
std::expected<void, KernelFailure> CheckDenseMxfp8(const DenseMxfp8Operands& operands);

// Quantizes X [m, k] (F16 or F32) to device::mxfp8::RowsLayout at `x_mxfp8`.
std::expected<void, KernelFailure> LaunchQuantizeInputMxfp8(void* stream, std::uint64_t x,
                                                            std::uint64_t x_mxfp8, int m, int k,
                                                            bool x_is_f32);

enum class Mxfp8GluKind : std::uint8_t {
  kSwiGlu = 0,
  kSwiGluClamp = 1,
  kSwiGluOai = 2,
};

// Fuses GLU(gate, up) [m, k] (F16 or F32) directly into
// device::mxfp8::RowsLayout at `x_mxfp8`, eliminating the intermediate F32/F16
// activation buffer DRAM round-trip. Bit-identical to GGML's GLU followed by
// LaunchQuantizeInputMxfp8.
std::expected<void, KernelFailure> LaunchGluToMxfp8(void* stream, std::uint64_t gate,
                                                    std::uint64_t up, std::uint64_t x_mxfp8, int m,
                                                    int k, bool inputs_are_f32,
                                                    Mxfp8GluKind glu_kind, float limit = 0.0f,
                                                    float alpha = 0.0f);

// Reconstructs columns [column, column + columns) of `weights` into MXFP8
// [columns, k] E4M3 codes + swizzled E8M0 scales at `w_mxfp8`.
std::expected<void, KernelFailure> LaunchReconstructHadMxfp8(void* stream, const Weights& weights,
                                                             std::uint64_t w_mxfp8, int column,
                                                             int columns);

// Runs the full dense EXL3 MXFP8 linear on `stream`.
std::expected<void, KernelFailure> LaunchDenseMxfp8(void* stream, int device, int sms,
                                                    std::uint32_t device_features,
                                                    const DenseMxfp8Operands& operands);

}  // namespace llmp::kernels::exl3

#endif  // LLMP_KERNELS_EXL3_MXFP8_RECON_H_
