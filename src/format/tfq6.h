// SPDX-FileCopyrightText: 2026 TensorFold contributors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// TFQ6 (TFP6 v6: zero-LUT pure-ALU IH-4 SWAR, 0.5..6.0 bpw mixed, A8 Hadamard)
// format constants, rate table, and checked byte-size arithmetic.
// Matches TensorFold `c1b50a18c` `zig/src/core/tfq6_format.zig` (Apache-2.0).

#ifndef LLMP_FORMAT_TFQ6_H_
#define LLMP_FORMAT_TFQ6_H_

#include <array>
#include <bit>
#include <cstdint>
#include <optional>

namespace llmp::format {

inline constexpr std::uint32_t kTfq6Magic = 0x36504654U;  // "TFP6" LE
inline constexpr std::uint32_t kTfq6Version = 6U;
inline constexpr std::uint64_t kTfq6Align16k = 16384U;
inline constexpr std::uint64_t kTfq6HeaderBytes = 64U;
inline constexpr std::uint64_t kTfq6TensorMetaBytes = 128U;
inline constexpr std::uint32_t kTfq6StateBits = 18U;
inline constexpr std::uint32_t kTfq6StateMask = 0x3FFFFU;
inline constexpr std::uint32_t kTfq6Seed = 0x9E375A5AU;
inline constexpr std::uint32_t kTfq6MinRateX2 = 1U;
inline constexpr std::uint32_t kTfq6MaxRateX2 = 12U;
inline constexpr std::uint32_t kTfq6NoVec = 0xFFFFFFFFU;

// TFP6 header and per-tensor metadata flags.
inline constexpr std::uint32_t kTfq6FlagHasSu = 1U << 0U;
inline constexpr std::uint32_t kTfq6FlagHasSv = 1U << 1U;
inline constexpr std::uint32_t kTfq6FlagPerRowblkRate = 1U << 2U;
inline constexpr std::uint32_t kTfq6FlagA8Hadamard = 1U << 3U;
inline constexpr std::uint32_t kTfq6ValidHdrFlags = kTfq6FlagA8Hadamard;
inline constexpr std::uint32_t kTfq6ValidMetaFlags =
    kTfq6FlagHasSu | kTfq6FlagHasSv | kTfq6FlagPerRowblkRate | kTfq6FlagA8Hadamard;

// IH-4 SWAR phase multipliers (phase = step & 3).
inline constexpr std::array<std::uint32_t, 4> kTfq6M0 = {0x6A09E667U, 0xBB67AE85U, 0x3C6EF373U,
                                                         0xA54FF53BU};
inline constexpr std::array<std::uint32_t, 4> kTfq6M1 = {0x510E527FU, 0x9B05688DU, 0x1F83D9ABU,
                                                         0x5BE0CD19U};

struct Tfq6RateSpec {
  std::uint32_t k_sc = 0;
  std::uint32_t f_bits = 0;
  std::uint32_t a_mul = 0;
  std::uint32_t b_mul = 0;
  std::uint32_t bias_byte = 0;
  std::uint32_t w_c = 0;
  std::uint32_t w_tot = 0;
  std::uint32_t unit_u32 = 0;

  constexpr float UnitF32() const noexcept { return std::bit_cast<float>(unit_u32); }
  constexpr std::uint32_t Block128Words() const noexcept { return w_tot * 64U; }
};

// Normative rate table indexed by `rate_x2` (0 unused; 1..12 valid).
inline constexpr std::array<Tfq6RateSpec, 13> kTfq6RateSpecs = {{
    {0, 0, 0, 0, 0, 0, 0, 0},
    {2, 0, 1, 0, 98, 4, 4, 0x3D99999AU},
    {4, 0, 1, 0, 98, 8, 8, 0x3DC28F5CU},
    {6, 0, 1, 0, 98, 12, 12, 0x3DD1EB85U},
    {8, 0, 1, 0, 98, 16, 16, 0x3DE56042U},
    {6, 1, 1, 6, 92, 12, 20, 0x3DC7AE14U},
    {8, 1, 1, 5, 93, 16, 24, 0x3DD91687U},
    {6, 2, 1, 3, 89, 12, 28, 0x3DCCCCCDU},
    {8, 2, 2, 5, 53, 16, 32, 0x3D54FDF4U},
    {6, 3, 3, 5, 3, 12, 36, 0x3CFDF3B6U},
    {8, 3, 3, 5, 3, 16, 40, 0x3CFDF3B6U},
    {6, 4, 3, 2, 8, 12, 44, 0x3D1374BCU},
    {8, 4, 3, 2, 8, 16, 48, 0x3D16BB99U},
}};

constexpr bool Tfq6ValidRateX2(std::uint32_t rate_x2) noexcept {
  return rate_x2 >= kTfq6MinRateX2 && rate_x2 <= kTfq6MaxRateX2;
}

constexpr const Tfq6RateSpec* Tfq6RateSpecOf(std::uint32_t rate_x2) noexcept {
  return Tfq6ValidRateX2(rate_x2) ? &kTfq6RateSpecs[rate_x2] : nullptr;
}

constexpr bool Tfq6F16IsFinite(std::uint16_t h) noexcept { return (h & 0x7C00U) != 0x7C00U; }

constexpr std::uint64_t Tfq6AlignUp8(std::uint64_t x) noexcept { return (x + 7ULL) & ~7ULL; }

constexpr std::uint64_t Tfq6AlignUp64(std::uint64_t x) noexcept { return (x + 63ULL) & ~63ULL; }

constexpr std::uint64_t Tfq6AlignUp16k(std::uint64_t x) noexcept {
  return (x + (kTfq6Align16k - 1ULL)) & ~(kTfq6Align16k - 1ULL);
}

// Checked row-block metadata byte size for `nbr = r / 128`.
std::optional<std::uint64_t> Tfq6RowblkMetaBytes(std::uint32_t nbr) noexcept;

// Checked number of FP16 block scales: `(r / 128) * (c / 128)`.
std::optional<std::uint64_t> Tfq6MatScales(std::uint32_t r, std::uint32_t c) noexcept;

// Checked number of U32 weight words for a uniform TFQ6 matrix `[r, c]` at `rate_x2`.
std::optional<std::uint64_t> Tfq6TensorU32Words(std::uint32_t r, std::uint32_t c,
                                                std::uint32_t rate_x2) noexcept;

// Checked byte size of the U32 weight words for a uniform TFQ6 matrix `[r, c]`.
std::optional<std::uint64_t> Tfq6TensorWeightBytes(std::uint32_t r, std::uint32_t c,
                                                   std::uint32_t rate_x2) noexcept;

// Checked byte size of a self-contained 64B-aligned TFQ6 projection slice envelope:
// [64B aligned codes] [64B aligned f16 scales] [optional 64B aligned su] [optional 64B aligned sv].
std::optional<std::uint64_t> Tfq6SliceEnvelopeBytes(std::uint32_t r, std::uint32_t c,
                                                    std::uint32_t rate_x2, bool has_su,
                                                    bool has_sv) noexcept;

}  // namespace llmp::format

#endif  // LLMP_FORMAT_TFQ6_H_
