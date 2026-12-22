// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Independent CPU reference decoder for FITQ 1.0 & 2.0 trellis codes, plain8,
// int8row, packedrow, sign bitsets, normalized Sylvester Hadamard rotations,
// and A16 / A8 products. Derived cleanly from Morrowmake/fitq FORMAT.md v1.0
// (Apache-2.0 / CC BY 4.0) and tpurtell/GPTQModel fitq.py / fitq_stream.py
// (Apache-2.0).

#ifndef LLMP_KERNELS_REFERENCE_DECODE_FITQ_H_
#define LLMP_KERNELS_REFERENCE_DECODE_FITQ_H_

#include <cstddef>
#include <cstdint>
#include <span>

#include "format/encoding.h"
#include "format/fitq.h"

namespace llmp::kernels::reference::fitq {

// Return true iff `nvals` is a positive multiple of 32 and all unused low pad
// bits in the ring's coarse/monolithic sub-stream are zero.
bool CheckPadBits(format::FitqCode code, std::span<const std::uint32_t> words, std::size_t nvals);

// Branchless SWAR step decode: map one L-bit state, step index, and fine word
// to 4 packed unsigned byte codes (byte v = value 4*t + v).
std::uint32_t DecodeStepWord(const format::FitqCodeInfo& info, std::uint32_t state,
                             std::uint32_t step, std::uint32_t fine_word);

// Extract the planar fine word for step `step` (f_bits in 0..4).
std::uint32_t ExtractFineWord(std::span<const std::uint32_t> fine_words, std::uint32_t step,
                              std::uint8_t fine_bits);

// Decode one circular ring of `nvals` (positive multiple of 32; 256 for a tile)
// into raw unsigned byte codes `q_out[0..nvals-1]`. Returns false on invalid
// code or buffer sizes.
bool DecodeRing(format::FitqCode code, std::span<const std::uint32_t> words, std::size_t nvals,
                std::span<std::uint8_t> q_out);

// Decode one 16x16 tile (`info->words_per_tile` u32 words) into 256 byte codes
// in row-major tile order (p = 16*r + c).
bool DecodeTile(format::FitqCode code, std::span<const std::uint32_t> words,
                std::span<std::uint8_t, 256> q_out);

// Convert IEEE-754 binary16 bits to float32 (exact, including subnormals).
float F16ToF32(std::uint16_t bits);

// Convert BF16 bits to float32.
float BF16ToF32(std::uint16_t bits);

// Rotated-basis weight arithmetic (FORMAT.md §6.7):
//   fl32(fl32((float(q) - centre) * unit) * s_row)
float PackedWeight(const format::FitqCodeInfo& info, std::uint8_t q, float unit, float s_row);

// Validate unused high bits in the final word are zero, then unpack LSB-first
// U32 sign words into `out[0..n-1]` (+1.0f for bit 0, -1.0f for bit 1).
bool UnpackSigns(std::span<const std::uint32_t> words, std::size_t n, std::span<float> out);
bool CheckSignPadding(std::span<const std::uint32_t> words, std::size_t n);

// Normalized Sylvester Walsh-Hadamard transform over consecutive blocks of
// `block` elements (`block` power of two dividing `data.size()`).
bool ApplyHadamardBlocks(std::span<float> data, std::size_t block);

// R_in(x) = had_b(sign_in * x) when rot_in > 1; identity when rot_in == 1.
bool ApplyInputRotation(std::span<float> data, std::size_t rot_in,
                        std::span<const std::uint32_t> sign_in_words);

// R_out^{-1}(y) = sign_out * had_b(y) when rot_out > 1; identity when rot_out == 1.
bool ApplyOutputRotationInverse(std::span<float> data, std::size_t rot_out,
                                std::span<const std::uint32_t> sign_out_words);

// Decode a packed matrix `[rows, cols]` (`[N, K]`) into rotated-basis FP32
// weights `w_rot[r * cols + c]`. Supports both output-major (FITQ 1.0) and
// input-major (FITQ 2.0) tile orders, and F16 or F32 row scales.
bool DecodeMatrixRotated(format::FitqCode code, std::size_t rows, std::size_t cols,
                         bool input_major, float unit, format::AffineScale scale_dtype,
                         std::span<const std::byte> streams, std::span<const std::byte> s_row,
                         std::span<float> w_rot);

// Decode a packed or plain8 matrix `[N, K]` into original-basis FP32 weights
// W = R_out^{-1}(W_tilde * R_in) (row-major [N, K]).
bool DecodeMatrixOriginal(format::FitqCode code, std::size_t rows, std::size_t cols,
                          bool input_major, float unit, format::AffineScale scale_dtype,
                          std::size_t rot_in, std::size_t rot_out, std::span<const std::byte> codes,
                          std::span<const std::byte> s_row, std::span<const std::uint32_t> in_signs,
                          std::span<const std::uint32_t> out_signs, std::span<float> w_orig);

// Decode a plain8 matrix `[N, K]` into rotated-basis FP32 weights:
//   (float(u8[r, c]) - 128.0f) * s_row[r]
bool DecodePlain8Rotated(std::size_t rows, std::size_t cols, format::AffineScale scale_dtype,
                         std::span<const std::uint8_t> u8, std::span<const std::byte> s_row,
                         std::span<float> w_rot);

// Decode an int8row lookup table row `[d]` (F16 scale):
//   fl32(float(scale_f16) * float(u8[c] - 128))
bool DecodeInt8Row(std::span<const std::uint8_t> u8_row, std::uint16_t scale_f16,
                   std::span<float> out);

// Decode a packedrow lookup table row `[d]` (d positive multiple of 32; F16 scale).
// Splits into floor(d/256) full 256-value rings plus an optional tail ring of d%256.
bool DecodePackedRow(format::FitqCode code, std::span<const std::uint32_t> row_words, std::size_t d,
                     float unit, std::uint16_t scale_f16, std::span<float> out);

// Reference A8 matrix-vector product y = R_out^{-1}(W_tilde * Q_a8(R_in(x))).
// `a8_block_size == 0` uses whole-vector per-token scaling (FITQ 1.0);
// `a8_block_size > 0` (e.g. 128) quantizes per block of `a8_block_size` (FITQ 2.0).
bool A8MatVec(format::FitqCode code, std::size_t rows, std::size_t cols, bool input_major,
              float unit, format::AffineScale scale_dtype, std::size_t rot_in, std::size_t rot_out,
              std::size_t a8_block_size, std::span<const std::byte> codes,
              std::span<const std::byte> s_row, std::span<const std::uint32_t> in_signs,
              std::span<const std::uint32_t> out_signs, std::span<const float> x,
              std::span<float> y);

}  // namespace llmp::kernels::reference::fitq

#endif  // LLMP_KERNELS_REFERENCE_DECODE_FITQ_H_
