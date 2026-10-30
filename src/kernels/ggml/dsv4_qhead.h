// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_KERNELS_GGML_DSV4_QHEAD_H_
#define LLMP_KERNELS_GGML_DSV4_QHEAD_H_

#include <cstdint>
#include <expected>

#include "ggml.h"
#include "kernels/ggml/tensors.h"

namespace llmp::kernels::ggml {

class LaunchContext;
inline constexpr const char* kDsv4QHeadName = "llmp.dsv4.qhead";

// Normal RoPE on an even suffix at an even offset, after unweighted F32
// RMSNorm. Parameters are graph-owned values, never device pointers.
struct Dsv4QHeadParams {
  float eps = 0;
  std::int32_t original_context = 0;
  float base = 0;
  float scale = 0;
  float extension = 0;
  float attention = 0;
  float beta_fast = 0;
  float beta_slow = 0;
  std::uint32_t dims = 64;
  std::uint32_t offset = 448;
};

// Shared logical admission: positive head and token counts, even suffix and
// offset, and signed byte extents. No model dimensions or token-count caps.
bool Dsv4QHeadShape(std::uint64_t width, std::uint64_t heads, std::uint64_t rows,
                    const Dsv4QHeadParams& params);
// The historically qualified body and launch, including the optional F16
// output, remain confined to their original corridor.
bool Dsv4QHeadLegacy(std::uint64_t width, std::uint64_t heads, std::uint64_t rows,
                     const Dsv4QHeadParams& params);
// Metadata selection only: packed F32[width,heads,rows,1], one packed I32
// position per token. Unsupported graphs keep both primitives.
bool Dsv4QHeadFits(const ggml_tensor* x, const ggml_tensor* positions,
                   const Dsv4QHeadParams& params);
// `type` F32, or F16 (experimental): the same values rounded to nearest.
ggml_tensor* Dsv4QHead(ggml_context* context, ggml_tensor* x, ggml_tensor* positions,
                       const Dsv4QHeadParams& params, ggml_type type = GGML_TYPE_F32);
Dsv4QHeadParams Dsv4QHeadParamsOf(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckDsv4QHead(const ggml_tensor* node);

// CUDA only. The graph directly protects input and output together, with
// no materialized RMSNorm tensor or scratch. Native F32 materialization and
// RoPE multiply/FMA ordering are explicit; completion belongs to the caller.
std::expected<void, KernelFailure> RunDsv4QHead(LaunchContext& launch, ggml_tensor* node);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_DSV4_QHEAD_H_
