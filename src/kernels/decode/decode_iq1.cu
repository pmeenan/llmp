// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Packed Q1_0 and IQ1_M under the shared product templates. IQ1_M's
// extraction ports ggml-quants.c:2676-2723 and the nibble table ordering
// from ggml-cuda/dequantize.cuh:385-407 at llama.cpp
// d81235049384534c167caea52b85a694f6103d14 (MIT). The table is included from
// that locked source, never generated or copied into llmpalooza.
// No GGML runtime dispatch or device-memory weight expansion.

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/templates.cuh"

namespace llmp::kernels::decode {
namespace {

static_assert(QK1_0 == kQ1_0Block && sizeof(block_q1_0) == kQ1_0BlockBytes);
static_assert(QK_K == kIq1MBlock && sizeof(block_iq1_m) == kIq1MBlockBytes);

struct Q1_0Blocks {
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 8U) * kQ1_0BlockBytes;
    const float d =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
    const std::uint32_t bits =
        __ldg(reinterpret_cast<const unsigned short*>(b + 2 + (seg % 8U) * 2U));
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = (bits & (1U << i)) != 0 ? d : -d;
  }
};

struct Iq1MBlocks {
  // Finite decoded values can exceed F16 (d * 15 * 1.125). A float
  // arithmetic trait omits MMA and makes grouped tiles use F32 FMA too.
  using Mma = float;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 16U) * kIq1MBlockBytes;
    const auto* sc = reinterpret_cast<const unsigned short*>(b + 48);
    const std::uint32_t scale_bits = (__ldg(sc) >> 12U) | ((__ldg(sc + 1) >> 8U) & 0x00f0U) |
                                     ((__ldg(sc + 2) >> 4U) & 0x0f00U) | (__ldg(sc + 3) & 0xf000U);
    const std::uint32_t sub = seg % 16U;
    const float d =
        __half2float(__ushort_as_half(static_cast<unsigned short>(scale_bits))) *
        static_cast<float>(2U * ((__ldg(sc + sub / 4U) >> (3U * (sub % 4U))) & 7U) + 1U);
    const std::uint32_t high = Byte(b + 32 + sub);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const std::uint32_t h = high >> (4 * g);
      const std::uint32_t index = Byte(b + 2 * sub + g) | ((h & 7U) << 8U);
      const std::uint32_t grid = __ldg(iq1s_grid_gpu + index);
      const float delta = (h & 8U) != 0 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const std::uint32_t code = (grid >> (8 * (j % 4) + 4 * (j / 4))) & 15U;
        v[8 * g + j] = d * (static_cast<float>(code) + delta);
      }
    }
  }
};

constexpr DecoderKernels kQ1 = KernelsOf<Q1_0Blocks>();
constexpr DecoderKernels kIq1 = KernelsOf<Iq1MBlocks>();

}  // namespace

const DecoderKernels* Iq1Kernels(DecoderId id) {
  if (id == DecoderId::kQ1_0Blocks) return &kQ1;
  if (id == DecoderId::kIq1MBlocks) return &kIq1;
  return nullptr;
}

}  // namespace llmp::kernels::decode
