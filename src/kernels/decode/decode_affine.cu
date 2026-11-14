// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Every template over the affine integer quantization decoder; the act-order
// decoder's row gather, and the input gathers its products run first (D-133).

#include <algorithm>

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/templates.cuh"

namespace llmp::kernels::decode {
namespace {

// The tile templates' element follows the operand: F16 for a model that
// computes in F16 (kAffineF16Tiles), BF16 otherwise; the decoded values are
// the same.
template <bool kMma>
Status LaunchAffineMatrix(const Args& a, Stream stream) {
  if constexpr (kMma) {
    if ((a.w.scale_type & kAffineF16Tiles) != 0)
      return LaunchMatrix<AffineSplitF16, true>(a, stream);
  }
  return LaunchMatrix<AffineSplit, kMma>(a, stream);
}
Status LaunchAffineGrouped(const Args& a, Stream stream) {
  return (a.w.scale_type & kAffineF16Tiles) != 0 ? LaunchGrouped<AffineSplitF16>(a, stream)
                                                 : LaunchGrouped<AffineSplit>(a, stream);
}
constexpr DecoderKernels AffineSplitKernels() {
  DecoderKernels k = KernelsOf<AffineSplit>();
  k.by_template[static_cast<int>(Template::kMatrix)] = &LaunchAffineMatrix<true>;
  k.by_template[static_cast<int>(Template::kMatrixFma)] = &LaunchAffineMatrix<false>;
  k.by_template[static_cast<int>(Template::kGrouped)] = &LaunchAffineGrouped;
  return k;
}
constexpr DecoderKernels kAffine = AffineSplitKernels();
// The permuted decoder's own kernel is the row gather (it places each value
// at its column); its products run AffineSplit over a gathered input.
constexpr DecoderKernels PermutedKernels() {
  DecoderKernels k{};
  k.by_template[static_cast<int>(Template::kRows)] = &LaunchRows<AffinePermuted>;
  return k;
}
constexpr DecoderKernels kAffinePermuted = PermutedKernels();

__global__ void __launch_bounds__(256) GatherColumnsKernel(const GatherColumnsArgs a) {
  for (std::uint32_t t = blockIdx.y; t < a.rows; t += gridDim.y) {
    const float* x = a.x + (static_cast<std::uint64_t>(t) * a.x_stride);
    float* out = a.out + (static_cast<std::uint64_t>(t) * a.k);
    for (std::uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < a.k;
         i += gridDim.x * blockDim.x) {
      const std::uint32_t c = __ldg(a.order + i);
      out[i] = c < a.k ? __ldg(x + c) : 0.0f;  // an entry past K reads 0
    }
  }
}

__global__ void __launch_bounds__(256) GatherPairsKernel(const GatherPairsArgs a) {
  const std::uint32_t e = blockIdx.y;
  const std::int32_t lo = __ldg(a.offsets + e);
  const std::int32_t hi = __ldg(a.offsets + e + 1);
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  const Operand& w = a.experts[e];
  const bool valid = w.k == a.k && w.input_order != nullptr;
  for (std::uint32_t p = begin + blockIdx.x; p < end; p += gridDim.x) {
    const std::int32_t r = __ldg(a.pair_rows + p);
    const bool ok = valid && r >= 0 && static_cast<std::uint32_t>(r) < a.x_rows;
    if (threadIdx.x == 0) a.out_rows[p] = ok ? static_cast<std::int32_t>(p) : -1;
    if (!ok) continue;
    const float* x = a.x + (static_cast<std::uint64_t>(r) * a.x_stride);
    float* out = a.out + (static_cast<std::uint64_t>(p) * a.k);
    for (std::uint32_t i = threadIdx.x; i < a.k; i += blockDim.x) {
      const std::uint32_t c = __ldg(w.input_order + i);
      out[i] = c < a.k ? __ldg(x + c) : 0.0f;
    }
  }
}

template <class T>
__global__ void __launch_bounds__(256) DequantRowsKernel(const DequantRowsArgs a) {
  const std::uint32_t segs = a.w.k / kSegment;
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * segs;
  T* out = static_cast<T*>(a.out);
  for (std::uint64_t i = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       i < total; i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    const auto r = static_cast<std::uint32_t>(i / segs);
    const auto seg = static_cast<std::uint32_t>(i % segs);
    Values v;
    AffineSplit::Load(a.w, a.first + r, seg, v);
    union {
      T h[kSegment];
      uint4 q[2];
    } packed;
#pragma unroll
    for (std::uint32_t j = 0; j < kSegment; ++j) packed.h[j] = FromFloat<T>(v[j]);
    auto* o = reinterpret_cast<uint4*>(out + (static_cast<std::uint64_t>(r) * a.w.k) +
                                       (static_cast<std::uint64_t>(seg) * kSegment));
    o[0] = packed.q[0];
    o[1] = packed.q[1];
  }
}

template <class T>
__global__ void __launch_bounds__(256) ConvertInputKernel(const ConvertInputArgs a) {
  T* out = static_cast<T*>(a.out);
  for (std::uint32_t t = blockIdx.y; t < a.rows; t += gridDim.y) {
    const float* x = a.x + (static_cast<std::uint64_t>(t) * a.x_stride);
    T* o = out + (static_cast<std::uint64_t>(t) * a.k);
    for (std::uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < a.k;
         i += gridDim.x * blockDim.x) {
      const std::uint32_t c = a.order != nullptr ? __ldg(a.order + i) : i;
      o[i] = FromFloat<T>(c < a.k ? __ldg(x + c) : 0.0f);
    }
  }
}

}  // namespace

Status LaunchDequantRows(const DequantRowsArgs& a, Stream stream) {
  if (a.rows == 0 || a.w.k == 0) return {};
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * (a.w.k / kSegment);
  const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>((total + 255U) / 256U, 65535U));
  auto* s = static_cast<cudaStream_t>(stream);
  if (a.f16) {
    DequantRowsKernel<__half><<<blocks, 256, 0, s>>>(a);
  } else {
    DequantRowsKernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(a);
  }
  return Launched("llmp.decode.dequant_rows");
}

Status LaunchConvertInput(const ConvertInputArgs& a, Stream stream) {
  if (a.k == 0 || a.rows == 0) return {};
  const dim3 grid(min((a.k + 255U) / 256U, 64U), min(a.rows, 65535U));
  auto* s = static_cast<cudaStream_t>(stream);
  if (a.f16) {
    ConvertInputKernel<__half><<<grid, 256, 0, s>>>(a);
  } else {
    ConvertInputKernel<__nv_bfloat16><<<grid, 256, 0, s>>>(a);
  }
  return Launched("llmp.decode.convert_input");
}

Status LaunchGatherColumns(const GatherColumnsArgs& a, Stream stream) {
  if (a.k == 0 || a.rows == 0) return {};
  const dim3 grid(min((a.k + 255U) / 256U, 64U), min(a.rows, 65535U));
  GatherColumnsKernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.gather_columns");
}

Status LaunchGatherPairs(const GatherPairsArgs& a, Stream stream) {
  if (a.experts_count == 0 || a.pairs == 0) return {};
  const dim3 grid(min(a.pairs, 64U), a.experts_count);
  GatherPairsKernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.gather_pairs");
}

const DecoderKernels* AffineKernels(DecoderId id) {
  return id == DecoderId::kAffineSplit      ? &kAffine
         : id == DecoderId::kAffinePermuted ? &kAffinePermuted
                                            : nullptr;
}

}  // namespace llmp::kernels::decode
