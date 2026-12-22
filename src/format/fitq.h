// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// FITQ 1.0 & 2.0 trellis code descriptors and checked byte-size arithmetic.
// Derived cleanly from Morrowmake/fitq FORMAT.md (v1.0, CC BY 4.0 / Apache-2.0)
// and tpurtell/GPTQModel fitq.py / fitq2.py (Apache-2.0) — zero code or design
// taken from any attribution-licensed engine.
//
// Never dispatch by bit width alone: `t6` (4*Q3 + 3*F, centre 112.5) and `fq6`
// (3*Q4 + 4*F, centre 120.0) share identical physical tile size (48 u32 words).

#ifndef LLMP_FORMAT_FITQ_H_
#define LLMP_FORMAT_FITQ_H_

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace llmp::format {

enum class FitqCode : std::uint8_t {
  kNone = 0,
  // FITQ 1.0 codes (Morrowmake/fitq FORMAT.md §6.1–6.3)
  kT2,
  kT2p5,
  kT3,
  kT3p5,
  kT4,
  kT5,
  kT6,
  // FITQ 2.0 codes (tpurtell/GPTQModel fitq.py / fitq2.py)
  kFq2,
  kFq2p5,
  kFq3,
  kFq3p5,
  kFq4,
  kFq4p5,
  kFq5,
  kFq5p5,
  kFq6,
  // Unpacked rotated 8-bit matrix (u8 - 128) * s_row
  kPlain8,
};

enum class FitqFamily : std::uint8_t {
  kNone = 0,
  kSyAv,
  kQ2,
  kQ3,
  kQ4,
  kPlain8,
};

struct FitqCodeInfo {
  FitqCode id = FitqCode::kNone;
  std::string_view name;
  FitqFamily family = FitqFamily::kNone;
  std::uint8_t state_bits = 0;        // L: 24 or 32
  std::uint8_t step_bits = 0;         // kS = kSc + 4 * fine_bits
  std::uint8_t coarse_step_bits = 0;  // kSc
  std::uint8_t fine_bits = 0;         // f per value (0..4)
  std::uint8_t words_per_tile = 0;    // W u32 words per 256-value tile
  std::uint8_t sc = 0;                // coarse multiplier
  std::uint8_t delta = 0;             // fine multiplier
  std::uint8_t q_max = 0;             // maximum decoded unsigned byte value
  std::uint16_t centre_256 = 0;       // exact 256 * centre
  std::uint32_t default_unit_bits = 0;
  bool v1_allowed = false;  // legal in FITQ 1.0 container
  bool v2_allowed = false;  // legal in FITQ 2.0 container
};

// Normative SWAR multipliers (phase = step & 3) shared by CPU reference and CUDA kernels.
inline constexpr std::array<std::uint32_t, 4> kFitqSyAvK = {0x229C08B7U, 0x1721C301U, 0x1CBE79B1U,
                                                            0xEF93FDEDU};
inline constexpr std::array<std::uint32_t, 4> kFitqK0 = {0xA4B0A0D3U, 0x56A38BFBU, 0x67BC822DU,
                                                         0xED744423U};
inline constexpr std::array<std::uint32_t, 4> kFitqK1 = {0xCA260199U, 0xE0A3BAE7U, 0x30541CA5U,
                                                         0x6764AA37U};

inline constexpr std::uint16_t kFitqMaxRotIn = 4096;
inline constexpr std::uint16_t kFitqMaxRotOut = 128;

// All concrete code descriptors (excludes kNone).
std::span<const FitqCodeInfo> FitqCodes();
const FitqCodeInfo* FitqCodeInfoOf(FitqCode code);
std::optional<FitqCode> FitqCodeByName(std::string_view name);

inline bool IsFitqTrellisCode(FitqCode code) {
  const auto* info = FitqCodeInfoOf(code);
  return info != nullptr && info->family != FitqFamily::kPlain8 &&
         info->family != FitqFamily::kNone;
}

inline bool IsFitqPowerOfTwo(std::uint64_t v) { return v != 0 && (v & (v - 1)) == 0; }

// Exact IEEE-754 binary32 check: finite, positive, and representable exactly in float.
bool IsValidFitqUnit(double value);
bool IsValidFitqUnitBits(std::uint32_t bits);
float FitqUnitFromBits(std::uint32_t bits);

// Checked byte-size helpers (return nullopt on invalid code, geometry, or uint64 overflow).
std::optional<std::uint64_t> FitqTileStreamBytes(FitqCode code, std::uint64_t k, std::uint64_t n);
std::optional<std::uint64_t> FitqPlain8Bytes(std::uint64_t k, std::uint64_t n);
// packedrow: d must be a positive multiple of 32; returns u32 words per row.
std::optional<std::uint64_t> FitqPackedRowWords(FitqCode code, std::uint64_t d);
std::optional<std::uint64_t> FitqPackedRowStreamBytes(FitqCode code, std::uint64_t d,
                                                      std::uint64_t rows);
// Number of unused low pad bits in the final coarse/monolithic word of a ring of `nvals`
// (positive multiple of 32). Returns nullopt for invalid code/nvals.
std::optional<std::uint32_t> FitqRingPadBits(FitqCode code, std::uint64_t nvals);
// U32 sign words and bytes for a vector of `n` signs (n >= 1).
std::optional<std::uint64_t> FitqSignWords(std::uint64_t n);
std::optional<std::uint64_t> FitqSignBytes(std::uint64_t n);

}  // namespace llmp::format

#endif  // LLMP_FORMAT_FITQ_H_
