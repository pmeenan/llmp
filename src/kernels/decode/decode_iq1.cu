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
static_assert(QK_K == kTq1_0Block && sizeof(block_tq1_0) == kTq1_0BlockBytes);
static_assert(QK_K == kTq2_0Block && sizeof(block_tq2_0) == kTq2_0BlockBytes);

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

struct Tq1_0Blocks {
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 16U) * kTq1_0BlockBytes;
    const float d =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b + 52))));
    const std::uint32_t s = seg % 16U;
    const std::uint8_t pow3[5] = {1, 3, 9, 27, 27 * 3};
    if (s < 10U) {
      const std::uint32_t n = s / 2U;
      const auto* qs_seg = b + (s % 2U) * 16U;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const std::uint8_t q = static_cast<std::uint8_t>(Byte(qs_seg + i) * pow3[n]);
        const std::int32_t xi =
            static_cast<std::int32_t>((static_cast<std::uint16_t>(q) * 3U) >> 8U) - 1;
        v[i] = static_cast<float>(xi) * d;
      }
    } else if (s < 15U) {
      const std::uint32_t n = s - 10U;
      const auto* qs_seg = b + 32U;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const std::uint8_t q = static_cast<std::uint8_t>(Byte(qs_seg + i) * pow3[n]);
        const std::int32_t xi =
            static_cast<std::int32_t>((static_cast<std::uint16_t>(q) * 3U) >> 8U) - 1;
        v[i] = static_cast<float>(xi) * d;
      }
    } else {
      const auto* qh = b + 48U;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const std::uint32_t n = static_cast<std::uint32_t>(i / 4);
        const std::uint32_t j = static_cast<std::uint32_t>(i % 4);
        const std::uint8_t q = static_cast<std::uint8_t>(Byte(qh + j) * pow3[n]);
        const std::int32_t xi =
            static_cast<std::int32_t>((static_cast<std::uint16_t>(q) * 3U) >> 8U) - 1;
        v[i] = static_cast<float>(xi) * d;
      }
    }
  }
};

struct Tq2_0Blocks {
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 16U) * kTq2_0BlockBytes;
    const float d =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b + 64))));
    const std::uint32_t s = seg % 16U;
    const std::uint32_t j = (s / 8U) * 32U;
    const std::uint32_t shift = ((s / 2U) % 4U) * 2U;
    const std::uint32_t m_base = (s % 2U) * 16U;
    const auto* qs_seg = b + j + m_base;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const std::uint32_t q = (Byte(qs_seg + i) >> shift) & 3U;
      v[i] = static_cast<float>(static_cast<std::int32_t>(q) - 1) * d;
    }
  }
};

struct Pq2_0Blocks {
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 8U) * kPq2_0BlockBytes;
    const float d =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
    const auto* qs = b + 2U + (seg % 8U) * 4U;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const std::uint32_t q = (Byte(qs + (i / 4)) >> ((i % 4) * 2)) & 3U;
      v[i] = static_cast<float>(static_cast<std::int32_t>(q) - 1) * d;
    }
  }
};

constexpr DecoderKernels kQ1 = KernelsOf<Q1_0Blocks>();
constexpr DecoderKernels kIq1 = KernelsOf<Iq1MBlocks>();
constexpr DecoderKernels kTq1 = KernelsOf<Tq1_0Blocks>();
constexpr DecoderKernels kTq2 = KernelsOf<Tq2_0Blocks>();
constexpr DecoderKernels kPq2 = KernelsOf<Pq2_0Blocks>();

}  // namespace

const DecoderKernels* Iq1Kernels(DecoderId id) {
  if (id == DecoderId::kQ1_0Blocks) return &kQ1;
  if (id == DecoderId::kIq1MBlocks) return &kIq1;
  if (id == DecoderId::kTq1_0Blocks) return &kTq1;
  if (id == DecoderId::kTq2_0Blocks) return &kTq2;
  if (id == DecoderId::kPq2_0Blocks) return &kPq2;
  return nullptr;
}

}  // namespace llmp::kernels::decode
