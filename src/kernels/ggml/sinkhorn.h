// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The standalone F32 Sinkhorn matrix. Its output owns all intermediate
// values; no allocation, stream or completion ownership lives here.
#ifndef LLMP_KERNELS_GGML_SINKHORN_H_
#define LLMP_KERNELS_GGML_SINKHORN_H_

#include <cmath>
#include <cstdint>
#include <expected>
#include <optional>

#include "ggml.h"
#include "kernels/ggml/tensors.h"

namespace llmp::kernels::ggml {
class LaunchContext;
inline constexpr const char* kSinkhornName = "llmp.hc.sinkhorn";

struct SinkhornParams {
  std::uint32_t streams = 0;
  std::uint32_t iterations = 0;
  std::uint32_t mix_offset = 0;
  std::uint32_t scale_index = 0;
  float eps = 0.0F;
};
struct SinkhornLayout {
  std::uint64_t cells = 0;
  std::uint64_t offset = 0;
  std::uint64_t scale = 0;
};
// Every tensor byte extent fits the signed offsets GGML represents. No
// dimension or iteration whitelist; U32 is the primitive's parameter ABI.
inline std::optional<SinkhornLayout> SinkhornShape(std::uint64_t mixes, std::uint64_t rows,
                                                   std::uint64_t scales, const SinkhornParams& p) {
  constexpr std::uint64_t max = INT64_MAX / sizeof(float);
  const std::uint64_t hc = p.streams;
  if (hc == 0 || p.iterations == 0 || !std::isfinite(p.eps) || p.eps < 0 || mixes == 0 ||
      rows == 0 || scales == 0 || mixes > max / rows || scales > max || hc > max / hc)
    return std::nullopt;
  const std::uint64_t cells = hc * hc;
  const std::uint64_t default_offset = mixes == cells ? 0 : 2 * hc;
  const std::uint64_t offset = p.mix_offset != 0 ? p.mix_offset : default_offset;
  const std::uint64_t default_scale = scales == 1 ? 0 : 2;
  const std::uint64_t scale = p.scale_index != 0 ? p.scale_index : default_scale;
  if (cells > max / rows || offset > mixes || cells > mixes - offset || scale >= scales)
    return std::nullopt;
  return SinkhornLayout{.cells = cells, .offset = offset, .scale = scale};
}

// Metadata only. Returns null before GGML construction for invalid shapes.
ggml_tensor* Sinkhorn(ggml_context* context, ggml_tensor* mixes, ggml_tensor* scale,
                      ggml_tensor* base, const SinkhornParams& params);
SinkhornParams SinkhornParamsOf(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckSinkhorn(const ggml_tensor* node);
// Bound graph allocation owners protect every operand through completion
// and capture replay. Refusal submits nothing; success is not retirement.
std::expected<void, KernelFailure> RunSinkhorn(LaunchContext& launch, ggml_tensor* node);
}  // namespace llmp::kernels::ggml
#endif  // LLMP_KERNELS_GGML_SINKHORN_H_
