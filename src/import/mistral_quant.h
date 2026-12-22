// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Mistral 5 / NemoChonk MXFP4 and block-32 MXFP8 import helpers.
//
// Important D-108 provenance note:
//   NemoChonk stores its 112 "MXFP8" linear matrices as master BF16 `.weight`
//   tensors `[out, in]` paired with F32 `.qscale_weight` tensors `[out, in/32]`
//   where every F32 value is an exact positive normal power of two (zero
//   mantissa, biased exponent in [1, 254]). Sampling the archived checkpoint
//   confirms `bf16_w / qscale_weight` does NOT generally round-trip losslessly
//   through FP8 E4M3FN. Therefore ConvertBf16Ue8m0ToMxfp8 is a numerically
//   lossy conversion matching Mistral's reference `quantize_weight_to_mxfp8`
//   loader (e8m0 = ieee_exp(s), q = e4m3fn_rtne(clamp(bf16_w / s, -448, 448))),
//   NEVER a lossless relayout.
//
//   Routed experts (`PackMxfp4RoutedExperts: true`) are stored as raw U8
//   packed E2M1 nibble matrices `[out, in/2]` (low nibble = even column 2*j,
//   high nibble = odd column 2*j+1) paired with raw U8 IEEE E8M0 exponent bytes
//   `[out, in/32]`, non-gated (`w1` and `w2` only). PackMxfp4Block losslessly
//   repacks each 32-element block into the 17-byte Layout::kGgmlBlocks
//   representation (`[1 B E8M0 | 16 B split-half E2M1]`), where output byte j
//   holds column j (low nibble) and column j+16 (high nibble), matching
//   `src/kernels/reference/decode.cc`.

#ifndef LLMP_IMPORT_MISTRAL_QUANT_H_
#define LLMP_IMPORT_MISTRAL_QUANT_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "import/error.h"

namespace llmp::import {

inline constexpr std::uint64_t kMxBlockElements = 32;
inline constexpr std::size_t kMxfp4PackedBytesPerBlock = 16;
inline constexpr std::size_t kMxfp4GgmlBlockBytes = 17;
inline constexpr float kE4m3fnMax = 448.0F;

// Validates that an IEEE-754 binary32 bit pattern is a finite, positive,
// normal exact power of two (sign == 0, mantissa == 0, biased exponent in
// [1, 254]) and returns its raw E8M0 biased exponent byte.
std::expected<std::uint8_t, Error> ValidateUe8m0ScaleBits(std::uint32_t f32_bits);

// Exact BF16 -> FP32 widening (bit shift, no rounding).
float Bf16BitsToFloat(std::uint16_t bf16_bits) noexcept;

// IEEE round-to-nearest-even FP8 E4M3FN encoding, clamped/saturated to
// [-448.0F, +448.0F] (0xFE / 0x7E). NaN encodes to 0x7F; signed zero is
// preserved (0x00 / 0x80). Subnormals round ties to even.
std::uint8_t FloatToE4m3fnRtne(float x) noexcept;

// Exact FP8 E4M3FN -> FP32 decoding (0x7F / 0xFF -> quiet NaN).
float E4m3fnToFloat(std::uint8_t code) noexcept;

// Exact FP4 E2M1 (low 4 bits) -> FP32 decoding.
float E2m1ToFloat(std::uint8_t nibble) noexcept;

// Converts master BF16 weights (`rows * cols * 2` little-endian bytes,
// `cols % 32 == 0`) paired with F32 power-of-two `.qscale_weight`
// (`rows * (cols / 32) * 4` little-endian bytes) into MXFP8 codes
// (`rows * cols` E4M3FN bytes) and raw E8M0 scale bytes
// (`rows * (cols / 32)` bytes). Every scale word is validated before any
// output byte is committed.
std::expected<void, Error> ConvertBf16Ue8m0ToMxfp8(std::span<const std::byte> bf16_weights,
                                                   std::span<const std::byte> f32_qscales,
                                                   std::uint64_t rows, std::uint64_t cols,
                                                   std::span<std::byte> out_codes,
                                                   std::span<std::byte> out_scales);

// Losslessly repacks one 32-element MXFP4 block (16 B even/odd packed E2M1 +
// 1 B E8M0) into a 17 B Layout::kGgmlBlocks block (`[e8m0, split_e2m1[0..15]]`,
// output byte j holding column j in low nibble and column j+16 in high nibble).
void PackMxfp4Block(std::span<const std::byte, kMxfp4PackedBytesPerBlock> packed_e2m1,
                    std::uint8_t e8m0_scale,
                    std::span<std::byte, kMxfp4GgmlBlockBytes> out_block) noexcept;

// Decodes one 17 B Layout::kGgmlBlocks MXFP4 block into 32 FP32 values
// (byte 1+j holds column j in low nibble and column j+16 in high nibble).
// Returns kQuantization if `e8m0` is 0xFF (NaN in OCP E8M0).
std::expected<std::array<float, kMxBlockElements>, Error> DecodeMxfp4Block(
    std::span<const std::byte, kMxfp4GgmlBlockBytes> block) noexcept;

}  // namespace llmp::import

#endif  // LLMP_IMPORT_MISTRAL_QUANT_H_
