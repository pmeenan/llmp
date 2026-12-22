// SPDX-FileCopyrightText: 2026 TensorFold contributors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Exact CPU reference decoder and matvec/MoE oracle for TFQ6 (TFP6 v6:
// zero-LUT pure-ALU IH-4 SWAR, 0.5..6.0 bpw mixed, A8 Hadamard).
// Matches TensorFold `c1b50a18c` `zig/src/core/tfq6_format.zig` and
// `zig/tests/hip/contract_tfq6_ref.zig` (Apache-2.0).

#ifndef LLMP_KERNELS_REFERENCE_TFQ6_REF_H_
#define LLMP_KERNELS_REFERENCE_TFQ6_REF_H_

#include <array>
#include <cstdint>
#include <span>

namespace llmp::kernels::reference::tfq6 {

enum class MoeActMode : std::uint32_t {
  kSwigluClamp = 0,
  kSwigluPlain = 1,
  kSwigluSoftcap = 2,
  kRelu2 = 3,
};

// Pure-ALU zero-LUT IH-4 SWAR 16x16 tile decoder producing signed int8 weights
// in [-125, +125]. Returns false on invalid rate_x2, short word span, or
// out-of-range decoded weight. Optionally outputs the 64 18-bit trellis states.
bool DecodeTfq6TileI8(std::span<const std::uint32_t> words, std::uint32_t rate_x2,
                      std::array<std::int8_t, 256>& out_i8,
                      std::array<std::uint32_t, 64>* out_states = nullptr) noexcept;

// Orthonormal 1D Sylvester FWHT-128 (`H_128 / sqrt(128)`).
void Fwht128F64(std::array<double, 128>& x) noexcept;
void Fwht128F32(std::array<float, 128>& x) noexcept;

// IEEE round-to-nearest-even helpers.
double RintF64(double x) noexcept;
float RintF32(float x) noexcept;

// IEEE-754 binary16 -> binary32 conversion (no vendor headers).
float HalfToF32(std::uint16_t h) noexcept;

// Dynamic per-group-128 symmetric INT8 quantization (matching contract_tfq6_ref.zig).
// Returns scale (0.0 for all-zero block, NaN if any input is non-finite).
float QuantA8F32(const std::array<float, 128>& rot, std::array<std::int8_t, 128>& out_q) noexcept;

// MoE activation matching `tfq6_common.cuh` / `contract_tfq6_ref.zig`.
float ActivateF32(float g, float u, MoeActMode mode, float p0, float p1) noexcept;

// Normative FP64 A16 or A8 (`use_a8 = true`) matvec (`y = W @ x`), matching
// `tfq6_format.zig:matvecRef`.
bool MatvecRefF64(std::span<const std::uint32_t> words, std::span<const std::uint16_t> scales,
                  std::uint32_t r, std::uint32_t c, std::uint32_t rate_x2,
                  std::span<const std::uint16_t> su, std::span<const std::uint16_t> sv,
                  std::span<const float> x, bool use_a8, std::span<double> y_out);

// Operation-for-operation FP32 A16 or A8 matvec (`y = W @ x`), matching
// `contract_tfq6_ref.zig:matvecExactF32`.
bool MatvecRefF32(std::span<const std::uint32_t> words, std::span<const std::uint16_t> scales,
                  std::uint32_t r, std::uint32_t c, std::uint32_t rate_x2,
                  std::span<const std::uint16_t> su, std::span<const std::uint16_t> sv,
                  std::span<const float> x, bool use_a8, std::span<float> y_out);

// Dequantizes a single uniform TFQ6 matrix (including su/sv/FWHT) to row-major F32 [r, c].
// Strictly for small test verification; never called on hot paths.
bool DecodeMatrixF32ForTest(std::span<const std::uint32_t> words,
                            std::span<const std::uint16_t> scales, std::uint32_t r, std::uint32_t c,
                            std::uint32_t rate_x2, std::span<const std::uint16_t> su,
                            std::span<const std::uint16_t> sv, std::span<float> out_w);

}  // namespace llmp::kernels::reference::tfq6

#endif  // LLMP_KERNELS_REFERENCE_TFQ6_REF_H_
