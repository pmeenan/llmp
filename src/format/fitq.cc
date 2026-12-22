// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "format/fitq.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace llmp::format {
namespace {

constexpr std::array<FitqCodeInfo, 17> kFitqCodes = {{
    // FITQ 1.0 (Morrowmake/fitq FORMAT.md §6.1–6.3, §6.7)
    {.id = FitqCode::kT2,
     .name = "t2",
     .family = FitqFamily::kSyAv,
     .state_bits = 32,
     .step_bits = 8,
     .coarse_step_bits = 8,
     .fine_bits = 0,
     .words_per_tile = 16,
     .sc = 1,
     .delta = 0,
     .q_max = 255,
     .centre_256 = 32347,
     .default_unit_bits = 0x3C99E99BU,
     .v1_allowed = true,
     .v2_allowed = false},
    {.id = FitqCode::kT2p5,
     .name = "t2p5",
     .family = FitqFamily::kSyAv,
     .state_bits = 32,
     .step_bits = 10,
     .coarse_step_bits = 10,
     .fine_bits = 0,
     .words_per_tile = 20,
     .sc = 1,
     .delta = 0,
     .q_max = 255,
     .centre_256 = 32347,
     .default_unit_bits = 0x3CA84241U,
     .v1_allowed = true,
     .v2_allowed = false},
    {.id = FitqCode::kT3,
     .name = "t3",
     .family = FitqFamily::kSyAv,
     .state_bits = 32,
     .step_bits = 12,
     .coarse_step_bits = 12,
     .fine_bits = 0,
     .words_per_tile = 24,
     .sc = 1,
     .delta = 0,
     .q_max = 255,
     .centre_256 = 32347,
     .default_unit_bits = 0x3CAB35F1U,
     .v1_allowed = true,
     .v2_allowed = false},
    {.id = FitqCode::kT3p5,
     .name = "t3p5",
     .family = FitqFamily::kQ2,
     .state_bits = 24,
     .step_bits = 14,
     .coarse_step_bits = 6,
     .fine_bits = 2,
     .words_per_tile = 28,
     .sc = 1,
     .delta = 4,
     .q_max = 42,
     .centre_256 = 5376,
     .default_unit_bits = 0x3E14F4B8U,
     .v1_allowed = true,
     .v2_allowed = false},
    {.id = FitqCode::kT4,
     .name = "t4",
     .family = FitqFamily::kQ3,
     .state_bits = 32,
     .step_bits = 16,
     .coarse_step_bits = 8,
     .fine_bits = 2,
     .words_per_tile = 32,
     .sc = 1,
     .delta = 4,
     .q_max = 57,
     .centre_256 = 7296,
     .default_unit_bits = 0x3DF62ACFU,
     .v1_allowed = true,
     .v2_allowed = false},
    {.id = FitqCode::kT5,
     .name = "t5",
     .family = FitqFamily::kQ3,
     .state_bits = 32,
     .step_bits = 20,
     .coarse_step_bits = 8,
     .fine_bits = 3,
     .words_per_tile = 40,
     .sc = 4,
     .delta = 7,
     .q_max = 229,
     .centre_256 = 29312,
     .default_unit_bits = 0x3D073D59U,
     .v1_allowed = true,
     .v2_allowed = false},
    {.id = FitqCode::kT6,
     .name = "t6",
     .family = FitqFamily::kQ3,
     .state_bits = 32,
     .step_bits = 24,
     .coarse_step_bits = 8,
     .fine_bits = 4,
     .words_per_tile = 48,
     .sc = 4,
     .delta = 3,
     .q_max = 225,
     .centre_256 = 28800,
     .default_unit_bits = 0x3D16A4F8U,
     .v1_allowed = true,
     .v2_allowed = false},
    // FITQ 2.0 (tpurtell/GPTQModel fitq.py / fitq2.py)
    {.id = FitqCode::kFq2,
     .name = "fq2",
     .family = FitqFamily::kQ3,
     .state_bits = 32,
     .step_bits = 8,
     .coarse_step_bits = 8,
     .fine_bits = 0,
     .words_per_tile = 16,
     .sc = 1,
     .delta = 0,
     .q_max = 45,
     .centre_256 = 5760,
     .default_unit_bits = 0x3E004030U,
     .v1_allowed = false,
     .v2_allowed = true},
    {.id = FitqCode::kFq2p5,
     .name = "fq2p5",
     .family = FitqFamily::kQ3,
     .state_bits = 32,
     .step_bits = 10,
     .coarse_step_bits = 10,
     .fine_bits = 0,
     .words_per_tile = 20,
     .sc = 1,
     .delta = 0,
     .q_max = 45,
     .centre_256 = 5760,
     .default_unit_bits = 0x3E05617AU,
     .v1_allowed = false,
     .v2_allowed = true},
    {.id = FitqCode::kFq3,
     .name = "fq3",
     .family = FitqFamily::kQ2,
     .state_bits = 32,
     .step_bits = 12,
     .coarse_step_bits = 8,
     .fine_bits = 1,
     .words_per_tile = 24,
     .sc = 1,
     .delta = 8,
     .q_max = 38,
     .centre_256 = 4864,
     .default_unit_bits = 0x3E18A01CU,
     .v1_allowed = false,
     .v2_allowed = true},
    {.id = FitqCode::kFq3p5,
     .name = "fq3p5",
     .family = FitqFamily::kQ2,
     .state_bits = 24,
     .step_bits = 14,
     .coarse_step_bits = 6,
     .fine_bits = 2,
     .words_per_tile = 28,
     .sc = 1,
     .delta = 4,
     .q_max = 42,
     .centre_256 = 5376,
     .default_unit_bits = 0x3E14F4B8U,
     .v1_allowed = false,
     .v2_allowed = true},
    {.id = FitqCode::kFq4,
     .name = "fq4",
     .family = FitqFamily::kQ3,
     .state_bits = 32,
     .step_bits = 16,
     .coarse_step_bits = 8,
     .fine_bits = 2,
     .words_per_tile = 32,
     .sc = 1,
     .delta = 4,
     .q_max = 57,
     .centre_256 = 7296,
     .default_unit_bits = 0x3DF62ACFU,
     .v1_allowed = false,
     .v2_allowed = true},
    {.id = FitqCode::kFq4p5,
     .name = "fq4p5",
     .family = FitqFamily::kQ3,
     .state_bits = 32,
     .step_bits = 18,
     .coarse_step_bits = 10,
     .fine_bits = 2,
     .words_per_tile = 36,
     .sc = 1,
     .delta = 4,
     .q_max = 57,
     .centre_256 = 7296,
     .default_unit_bits = 0x3DFCE181U,
     .v1_allowed = false,
     .v2_allowed = true},
    {.id = FitqCode::kFq5,
     .name = "fq5",
     .family = FitqFamily::kQ3,
     .state_bits = 32,
     .step_bits = 20,
     .coarse_step_bits = 8,
     .fine_bits = 3,
     .words_per_tile = 40,
     .sc = 4,
     .delta = 7,
     .q_max = 229,
     .centre_256 = 29312,
     .default_unit_bits = 0x3D073D59U,
     .v1_allowed = false,
     .v2_allowed = true},
    {.id = FitqCode::kFq5p5,
     .name = "fq5p5",
     .family = FitqFamily::kQ3,
     .state_bits = 24,
     .step_bits = 22,
     .coarse_step_bits = 6,
     .fine_bits = 4,
     .words_per_tile = 44,
     .sc = 3,
     .delta = 4,
     .q_max = 195,
     .centre_256 = 24960,
     .default_unit_bits = 0x3D1DDC2BU,
     .v1_allowed = false,
     .v2_allowed = true},
    {.id = FitqCode::kFq6,
     .name = "fq6",
     .family = FitqFamily::kQ4,
     .state_bits = 32,
     .step_bits = 24,
     .coarse_step_bits = 8,
     .fine_bits = 4,
     .words_per_tile = 48,
     .sc = 3,
     .delta = 4,
     .q_max = 240,
     .centre_256 = 30720,
     .default_unit_bits = 0x3D116618U,
     .v1_allowed = false,
     .v2_allowed = true},
    // Rotated plain8
    {.id = FitqCode::kPlain8,
     .name = "plain8",
     .family = FitqFamily::kPlain8,
     .state_bits = 0,
     .step_bits = 0,
     .coarse_step_bits = 0,
     .fine_bits = 0,
     .words_per_tile = 0,
     .sc = 1,
     .delta = 0,
     .q_max = 255,
     .centre_256 = 32768,
     .default_unit_bits = 0,
     .v1_allowed = true,
     .v2_allowed = true},
}};

constexpr bool CheckTable() {
  for (std::size_t i = 0; i < kFitqCodes.size(); ++i) {
    if (static_cast<std::size_t>(kFitqCodes[i].id) != i + 1) return false;
    const auto& c = kFitqCodes[i];
    if (c.family != FitqFamily::kPlain8) {
      if (c.step_bits != c.coarse_step_bits + 4U * c.fine_bits) return false;
      if (c.words_per_tile != 2U * c.step_bits) return false;
    }
  }
  return true;
}
static_assert(CheckTable(), "FITQ code table order and geometry");

std::optional<std::uint64_t> CheckedMul(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  if (__builtin_mul_overflow(a, b, &out)) return std::nullopt;
  return out;
}

std::optional<std::uint64_t> CheckedAdd(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  if (__builtin_add_overflow(a, b, &out)) return std::nullopt;
  return out;
}

}  // namespace

std::span<const FitqCodeInfo> FitqCodes() { return kFitqCodes; }

const FitqCodeInfo* FitqCodeInfoOf(FitqCode code) {
  const auto idx = static_cast<std::size_t>(code);
  if (idx == 0 || idx > kFitqCodes.size()) return nullptr;
  return &kFitqCodes[idx - 1];
}

std::optional<FitqCode> FitqCodeByName(std::string_view name) {
  const auto found =
      std::ranges::find_if(kFitqCodes, [name](const FitqCodeInfo& c) { return c.name == name; });
  if (found == kFitqCodes.end()) return std::nullopt;
  return found->id;
}

bool IsValidFitqUnit(double value) {
  if (!std::isfinite(value) || value <= 0.0) return false;
  const auto f = static_cast<float>(value);
  return std::isfinite(f) && f > 0.0f && static_cast<double>(f) == value;
}

bool IsValidFitqUnitBits(std::uint32_t bits) {
  // Positive finite binary32: sign bit 0, exponent != 0xFF, value > 0.
  if ((bits & 0x80000000U) != 0U) return false;
  if ((bits & 0x7F800000U) == 0x7F800000U) return false;
  return bits != 0U;
}

float FitqUnitFromBits(std::uint32_t bits) { return std::bit_cast<float>(bits); }

std::optional<std::uint64_t> FitqTileStreamBytes(FitqCode code, std::uint64_t k, std::uint64_t n) {
  const auto* info = FitqCodeInfoOf(code);
  if (!info || info->family == FitqFamily::kPlain8) return std::nullopt;
  if (k == 0 || n == 0 || k % 16 != 0 || n % 16 != 0) return std::nullopt;
  const auto tiles = CheckedMul(k / 16, n / 16);
  if (!tiles) return std::nullopt;
  const auto tile_bytes = static_cast<std::uint64_t>(info->words_per_tile) * 4ULL;
  return CheckedMul(*tiles, tile_bytes);
}

std::optional<std::uint64_t> FitqPlain8Bytes(std::uint64_t k, std::uint64_t n) {
  if (k == 0 || n == 0 || k % 16 != 0 || n % 16 != 0) return std::nullopt;
  return CheckedMul(k, n);
}

std::optional<std::uint64_t> FitqPackedRowWords(FitqCode code, std::uint64_t d) {
  const auto* info = FitqCodeInfoOf(code);
  if (!info || info->family == FitqFamily::kPlain8) return std::nullopt;
  if (d == 0 || d % 32 != 0) return std::nullopt;
  const std::uint64_t full = d / 256;
  const std::uint64_t tail = d % 256;
  const auto full_words = CheckedMul(full, info->words_per_tile);
  if (!full_words) return std::nullopt;
  std::uint64_t tail_words = 0;
  if (tail != 0) {
    const std::uint64_t n_steps = tail / 4;
    const std::uint64_t bits = n_steps * info->step_bits;
    tail_words = (bits + 31) / 32;
  }
  return CheckedAdd(*full_words, tail_words);
}

std::optional<std::uint64_t> FitqPackedRowStreamBytes(FitqCode code, std::uint64_t d,
                                                      std::uint64_t rows) {
  if (rows == 0) return std::nullopt;
  const auto words_per_row = FitqPackedRowWords(code, d);
  if (!words_per_row) return std::nullopt;
  const auto row_bytes = CheckedMul(*words_per_row, 4ULL);
  if (!row_bytes) return std::nullopt;
  return CheckedMul(*row_bytes, rows);
}

std::optional<std::uint32_t> FitqRingPadBits(FitqCode code, std::uint64_t nvals) {
  const auto* info = FitqCodeInfoOf(code);
  if (!info || info->family == FitqFamily::kPlain8) return std::nullopt;
  if (nvals == 0 || nvals % 32 != 0) return std::nullopt;
  const std::uint64_t n_steps = nvals / 4;
  const auto coarse_bits = CheckedMul(n_steps, info->coarse_step_bits);
  if (!coarse_bits) return std::nullopt;
  const std::uint64_t words = (*coarse_bits + 31) / 32;
  const std::uint64_t total_bits = words * 32;
  return static_cast<std::uint32_t>(total_bits - *coarse_bits);
}

std::optional<std::uint64_t> FitqSignWords(std::uint64_t n) {
  if (n == 0) return std::nullopt;
  return (n / 32) + ((n % 32) != 0 ? 1ULL : 0ULL);
}

std::optional<std::uint64_t> FitqSignBytes(std::uint64_t n) {
  const auto words = FitqSignWords(n);
  if (!words) return std::nullopt;
  return CheckedMul(*words, 4ULL);
}

}  // namespace llmp::format
