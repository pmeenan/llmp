// SPDX-FileCopyrightText: 2025 Turboderp
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

#include "kernels/exl3/upstream_gemv.h"

#include <algorithm>
#include <optional>

#include "execution/registry.h"
#include "kernels/exl3/validate.h"

namespace llmp::kernels::exl3 {

CcClass UpstreamCcClass(std::uint32_t features) {
  if ((features & execution::kBlockScaledMma) != 0U) {
    return CcClass::kBlackwell;
  }
  if ((features & execution::kTma) != 0U) {
    return CcClass::kHopper;
  }
  if ((features & execution::kHwFp8) != 0U) {
    return CcClass::kAda;
  }
  if ((features & execution::kBf16Mma) != 0U) {
    return CcClass::kAmpere;
  }
  return CcClass::kOld;
}

MoeCoopChoices MoeCoopChoicesFor(std::uint32_t features) {
  return MoeCoopChoices{.narrow_short_k = (features & execution::kHwFp4) != 0U,
                        .pdl = (features & execution::kPdl) != 0U};
}

// exl3_gemv_cfg(cc, size_m, size_k, size_n, K, cb, mode = 1,
// narrow_coresident), line for line.
int UpstreamGemvConfig(CcClass cc, int m, int k, int n, int bits, int codebook,
                       int narrow_coresident, bool half_bit) {
  if (half_bit) {
    return -1;
  }
  if (bits < 2 || bits > 4) {
    return -1;
  }
  if (bits != 4 && codebook == 0) {
    return -1;
  }
  if (m > kGemvMaxRows) {
    return -1;
  }
  if (k % 128 != 0 || n % 128 != 0) {
    return -1;
  }
  if (bits == 2) {
    return n <= 8192 ? 0 : 1;
  }
  if (bits == 3 && cc == CcClass::kAda) {
    return n <= 8192 ? 0 : 1;
  }
  if (n / 32 <= narrow_coresident) {
    return 0;
  }
  if (k <= 2048 && n <= 8192) {
    return 0;
  }
  if (bits == 3) {
    return -1;
  }
  if (n >= 8192 && k <= 4096) {
    return 1;
  }
  if (n >= 8192 && n <= 10240 && k <= 5120 && cc == CcClass::kAmpere) {
    return 1;
  }
  return -1;
}

std::optional<GemvPlan> UpstreamGemvPlan(CcClass cc, int m, int k, int n, int bits, int codebook,
                                         int narrow_coresident, int wide_coresident,
                                         bool half_bit) {
  // exl3_gemv_try_launch's integer-rate checks, before the heuristic.
  if (half_bit || bits < 2 || bits > 4 || (bits != 4 && codebook == 0) || m > kGemvMaxRows ||
      k % 128 != 0 || n % 128 != 0) {
    return std::nullopt;
  }
  const int config = UpstreamGemvConfig(cc, m, k, n, bits, codebook, narrow_coresident, half_bit);
  if (config < 0) {
    return std::nullopt;
  }
  const int blocks =
      std::min(n / GemvColumns(config), config == 0 ? narrow_coresident : wide_coresident);
  if (blocks < 1) {
    return std::nullopt;
  }
  return GemvPlan{.config = config, .blocks = blocks};
}

}  // namespace llmp::kernels::exl3
