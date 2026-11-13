// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The section of GGML's interleaved multi-section rotation (IMROPE,
// ggml_mrope_cache_init's rule; M-RoPE: the Qwen3.5 family's and
// Qwen3-VL's text) a rotated pair takes, for the fused kernels that rotate
// by a step's four-section positions (llmp_fused.cu's and qsa_sparse.cu's
// QSA prep). `sections` holds the four sections' pairs a byte each
// (PackedSections, section i at bits 8i); 0 puts every pair in the first.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace llmp::kernels::ggml {

__device__ __forceinline__ int ImropeSection(std::int64_t pair, std::uint32_t sections) {
  const auto s0 = static_cast<std::int64_t>(sections & 255U);
  const auto s1 = static_cast<std::int64_t>((sections >> 8U) & 255U);
  const auto s2 = static_cast<std::int64_t>((sections >> 16U) & 255U);
  const auto s3 = static_cast<std::int64_t>(sections >> 24U);
  const std::int64_t total = s0 + s1 + s2 + s3;
  if (total == 0) return 0;
  const std::int64_t sector = pair % total;
  if (sector % 3 == 1 && sector < 3 * s1) return 1;
  if (sector % 3 == 2 && sector < 3 * s2) return 2;
  if (sector % 3 == 0 && sector < 3 * s0) return 0;
  return 3;
}

}  // namespace llmp::kernels::ggml
