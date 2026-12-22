// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/mistral_quant.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <span>
#include <string_view>

namespace llmp::import {
namespace {

constexpr std::uint32_t kF32SignMask = 0x80000000U;
constexpr std::uint32_t kF32ExpMask = 0x7F800000U;
constexpr std::uint32_t kF32MantMask = 0x007FFFFFU;

std::unexpected<Error> FailQuant(std::string_view reason, std::uint64_t item = kNoItem) {
  return std::unexpected(Error{.rule = Rule::kQuantization, .reason = reason, .item = item});
}

constexpr std::array<float, 16> kE2m1Table = {
    0.0F,  0.5F,  1.0F,  1.5F,  2.0F,  3.0F,  4.0F,  6.0F,
    -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F,
};

std::uint16_t ReadU16Le(const std::byte* p) noexcept {
  return static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[0])) |
         static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[1]) << 8U);
}

std::uint32_t ReadU32Le(const std::byte* p) noexcept {
  return static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[0])) |
         (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[1])) << 8U) |
         (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[2])) << 16U) |
         (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[3])) << 24U);
}

}  // namespace

std::expected<std::uint8_t, Error> ValidateUe8m0ScaleBits(std::uint32_t f32_bits) {
  if ((f32_bits & (kF32SignMask | kF32MantMask)) != 0U) {
    return FailQuant("MXFP8 qscale_weight is not a positive power of two");
  }
  const std::uint32_t exp = (f32_bits & kF32ExpMask) >> 23U;
  if (exp == 0U || exp >= 255U) {
    return FailQuant("MXFP8 qscale_weight exponent is zero, subnormal, infinite, or NaN");
  }
  return static_cast<std::uint8_t>(exp);
}

float Bf16BitsToFloat(std::uint16_t bf16_bits) noexcept {
  const std::uint32_t f32_bits = static_cast<std::uint32_t>(bf16_bits) << 16U;
  return std::bit_cast<float>(f32_bits);
}

std::uint8_t FloatToE4m3fnRtne(float x) noexcept {
  if (std::isnan(x)) return 0x7FU;
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
  const std::uint8_t sign = static_cast<std::uint8_t>((bits >> 24U) & 0x80U);
  const float ax = std::fabs(x);
  if (ax == 0.0F) return sign;
  if (ax >= kE4m3fnMax) return static_cast<std::uint8_t>(sign | 0x7EU);

  // Extract normalized F32 components (ax > 0 and ax < 448).
  const int f32_exp = static_cast<int>((bits & kF32ExpMask) >> 23U) - 127;
  const std::uint32_t f32_sig = (bits & kF32MantMask) | 0x00800000U;  // 24-bit significand

  // E4M3FN bias is 7. Minimum normal is 2^-6; minimum subnormal is 2^-9.
  const int e4m3_exp = f32_exp + 7;
  if (e4m3_exp >= 1) {
    // Normal range: 3 explicit mantissa bits, round bits are bottom 20 of f32_sig.
    const std::uint32_t mant = (f32_sig >> 20U) & 0x7U;
    const std::uint32_t rem = f32_sig & 0xFFFFFU;
    const std::uint32_t half = 0x80000U;
    std::uint32_t rounded_mant = mant;
    int rounded_exp = e4m3_exp;
    if (rem > half || (rem == half && (mant & 1U) != 0U)) {
      ++rounded_mant;
      if (rounded_mant == 8U) {
        rounded_mant = 0U;
        ++rounded_exp;
      }
    }
    // E4M3FN max finite value is exp=15, mant=6 (448.0). exp=15, mant=7 is NaN.
    if (rounded_exp > 15 || (rounded_exp == 15 && rounded_mant >= 7U)) {
      return static_cast<std::uint8_t>(sign | 0x7EU);
    }
    return static_cast<std::uint8_t>(sign | (static_cast<std::uint32_t>(rounded_exp) << 3U) |
                                     rounded_mant);
  }

  // Subnormal / underflow range: shift = (1 - e4m3_exp) + 20 = 21 - e4m3_exp.
  const int shift = 21 - e4m3_exp;
  if (shift > 24) return sign;
  const std::uint32_t q = f32_sig >> shift;
  const std::uint32_t mask = (std::uint32_t{1} << shift) - 1U;
  const std::uint32_t rem = f32_sig & mask;
  const std::uint32_t half = std::uint32_t{1} << (shift - 1);
  std::uint32_t rounded = q;
  if (rem > half || (rem == half && (q & 1U) != 0U)) {
    ++rounded;
  }
  // Carry into smallest normal (exp=1, mant=0 -> 0x08) works naturally!
  return static_cast<std::uint8_t>(sign | rounded);
}

float E4m3fnToFloat(std::uint8_t code) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(code & 0x80U) << 24U;
  const std::uint32_t exp = (code >> 3U) & 0xFU;
  const std::uint32_t mant = code & 0x7U;
  if (exp == 15U && mant == 7U) return std::bit_cast<float>(sign | 0x7FC00000U);
  if (exp == 0U) {
    if (mant == 0U) return std::bit_cast<float>(sign);
    const float v = static_cast<float>(mant) * (1.0F / 512.0F);
    return sign != 0U ? -v : v;
  }
  const std::uint32_t f32_exp = (exp - 7U + 127U) << 23U;
  const std::uint32_t f32_mant = mant << 20U;
  return std::bit_cast<float>(sign | f32_exp | f32_mant);
}

float E2m1ToFloat(std::uint8_t nibble) noexcept { return kE2m1Table[nibble & 0xFU]; }

std::expected<void, Error> ConvertBf16Ue8m0ToMxfp8(std::span<const std::byte> bf16_weights,
                                                   std::span<const std::byte> f32_qscales,
                                                   std::uint64_t rows, std::uint64_t cols,
                                                   std::span<std::byte> out_codes,
                                                   std::span<std::byte> out_scales) {
  if (rows == 0 || cols == 0 || (cols % kMxBlockElements) != 0) {
    return FailQuant("MXFP8 conversion shape must be positive with cols a multiple of 32");
  }
  std::uint64_t total_elems = 0;
  std::uint64_t total_blocks = 0;
  std::uint64_t weight_bytes = 0;
  std::uint64_t scale_bytes = 0;
  const std::uint64_t blocks_per_row = cols / kMxBlockElements;
  if (__builtin_mul_overflow(rows, cols, &total_elems) ||
      __builtin_mul_overflow(rows, blocks_per_row, &total_blocks) ||
      __builtin_mul_overflow(total_elems, std::uint64_t{2}, &weight_bytes) ||
      __builtin_mul_overflow(total_blocks, std::uint64_t{4}, &scale_bytes)) {
    return FailQuant("MXFP8 conversion byte count overflows");
  }
  if (bf16_weights.size() != weight_bytes || f32_qscales.size() != scale_bytes ||
      out_codes.size() != total_elems || out_scales.size() != total_blocks) {
    return FailQuant("MXFP8 conversion buffer sizes disagree with matrix shape");
  }

  // First pass: validate every scale word and every BF16 weight (refuse
  // non-finite NaN/Inf before clamping) before modifying any output byte.
  for (std::uint64_t b = 0; b < total_blocks; ++b) {
    const std::uint32_t bits = ReadU32Le(f32_qscales.data() + (b * 4U));
    if (auto exp = ValidateUe8m0ScaleBits(bits); !exp) {
      return std::unexpected(
          Error{.rule = Rule::kQuantization, .reason = exp.error().reason, .item = b});
    }
    const std::uint64_t elem_base = b * kMxBlockElements;
    for (std::uint64_t j = 0; j < kMxBlockElements; ++j) {
      const std::uint64_t idx = elem_base + j;
      const float w = Bf16BitsToFloat(ReadU16Le(bf16_weights.data() + (idx * 2U)));
      if (!std::isfinite(w)) {
        return FailQuant("MXFP8 master BF16 weight is NaN or infinite", idx);
      }
    }
  }

  // Second pass: emit raw E8M0 exponents and RTNE E4M3FN codes.
  for (std::uint64_t b = 0; b < total_blocks; ++b) {
    const std::uint32_t s_bits = ReadU32Le(f32_qscales.data() + (b * 4U));
    const std::uint8_t exp = static_cast<std::uint8_t>((s_bits & kF32ExpMask) >> 23U);
    out_scales[b] = std::byte{exp};
    const float scale = std::bit_cast<float>(s_bits);
    const std::uint64_t elem_base = b * kMxBlockElements;
    for (std::uint64_t j = 0; j < kMxBlockElements; ++j) {
      const std::uint64_t idx = elem_base + j;
      const float w = Bf16BitsToFloat(ReadU16Le(bf16_weights.data() + (idx * 2U)));
      const float scaled = std::clamp(w / scale, -kE4m3fnMax, kE4m3fnMax);
      out_codes[idx] = std::byte{FloatToE4m3fnRtne(scaled)};
    }
  }
  return {};
}

void PackMxfp4Block(std::span<const std::byte, kMxfp4PackedBytesPerBlock> packed_e2m1,
                    std::uint8_t e8m0_scale,
                    std::span<std::byte, kMxfp4GgmlBlockBytes> out_block) noexcept {
  // Repack from source adjacent order (byte k: col 2k low, col 2k+1 high) into
  // GGML Layout::kGgmlBlocks split-half order (byte 1+j: col j low, col j+16 high).
  out_block[0] = std::byte{e8m0_scale};
  for (std::size_t j = 0; j < kMxfp4PackedBytesPerBlock; ++j) {
    const std::uint8_t lo_byte = std::to_integer<std::uint8_t>(packed_e2m1[j / 2U]);
    const std::uint8_t lo = ((j & 1U) == 0U) ? (lo_byte & 0xFU) : ((lo_byte >> 4U) & 0xFU);
    const std::size_t hi_col = j + kMxfp4PackedBytesPerBlock;
    const std::uint8_t hi_byte = std::to_integer<std::uint8_t>(packed_e2m1[hi_col / 2U]);
    const std::uint8_t hi = ((hi_col & 1U) == 0U) ? (hi_byte & 0xFU) : ((hi_byte >> 4U) & 0xFU);
    out_block[1 + j] = std::byte{static_cast<std::uint8_t>(lo | (hi << 4U))};
  }
}

std::expected<std::array<float, kMxBlockElements>, Error> DecodeMxfp4Block(
    std::span<const std::byte, kMxfp4GgmlBlockBytes> block) noexcept {
  const std::uint8_t e8m0 = std::to_integer<std::uint8_t>(block[0]);
  if (e8m0 == 0xFFU) {
    return FailQuant("MXFP4 block contains NaN E8M0 scale (0xFF)");
  }
  // E8M0 biased exponent: 0 -> 2^-127 (F32 subnormal 0x00400000),
  // 1..254 -> normal F32 2^(e8m0 - 127).
  const std::uint32_t scale_bits =
      e8m0 == 0U ? 0x00400000U : (static_cast<std::uint32_t>(e8m0) << 23U);
  const float scale = std::bit_cast<float>(scale_bits);
  std::array<float, kMxBlockElements> out{};
  for (std::size_t j = 0; j < kMxfp4PackedBytesPerBlock; ++j) {
    const std::uint8_t byte = std::to_integer<std::uint8_t>(block[1 + j]);
    out[j] = E2m1ToFloat(byte & 0xFU) * scale;
    out[j + kMxfp4PackedBytesPerBlock] = E2m1ToFloat((byte >> 4U) & 0xFU) * scale;
  }
  return out;
}

}  // namespace llmp::import
