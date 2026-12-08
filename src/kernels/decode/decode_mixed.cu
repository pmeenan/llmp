// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The GLU over pairs of different decoders (D-108: fused kernels take a
// decoder per input, so differently encoded operands fuse): MXFP8 gate
// with a BF16 up, and an NVFP4 gate with a Q8_0 up. Further pairs are an
// instantiation each, added where a model mixes them.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/templates.cuh"

namespace llmp::kernels::decode {
namespace {

__global__ void Exl3RingRowsKernel(Args a) {
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t g = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t group = a.w.group;
  const std::uint32_t k_bits = a.w.bits;
  if (r >= a.rows || tid >= group) return;

  const std::int32_t id = a.ids[r];
  float* out_row = a.y + (static_cast<std::uint64_t>(r) * a.y_stride) + (g * group);
  if (id < 0 || static_cast<std::uint32_t>(id) >= a.w.rows) {
    if (a.bad != nullptr && tid == 0 && g == 0) {
      atomicExch(a.bad, 1);
    }
    out_row[tid] = 0.0f;
    return;
  }

  extern __shared__ std::uint8_t smem[];
  auto* sh_syms = reinterpret_cast<std::uint16_t*>(smem);
  auto* sh_vals = reinterpret_cast<float*>(smem + ((group * sizeof(std::uint16_t) + 15U) & ~15U));

  const std::uint32_t stream_words = (group * k_bits) / 16U;
  const std::uint32_t words_per_group = 1U + stream_words;
  const std::uint8_t* row_ptr = a.w.data + (static_cast<std::uint64_t>(id) * a.w.row_bytes);
  const auto* grp_words =
      reinterpret_cast<const std::uint16_t*>(row_ptr) + (static_cast<std::uint64_t>(g) * words_per_group);

  const float scale = __half2float(__ushort_as_half(grp_words[0]));
  const std::uint32_t bit = tid * k_bits;
  const std::uint32_t w0 = bit >> 4U;
  const std::uint32_t w1 = (w0 + 1U) % stream_words;
  const std::uint32_t window = static_cast<std::uint32_t>(grp_words[1U + w0]) |
                               (static_cast<std::uint32_t>(grp_words[1U + w1]) << 16U);
  sh_syms[tid] = static_cast<std::uint16_t>((window >> (bit & 15U)) & ((1U << k_bits) - 1U));
  __syncthreads();

  std::uint32_t state = 0;
  for (std::uint32_t j = 0; j * k_bits < 16U; ++j) {
    const std::uint32_t idx = (tid + group - (j % group)) % group;
    state |= static_cast<std::uint32_t>(sh_syms[idx]) << (j * k_bits);
  }
  state &= 0xFFFFU;

  const std::uint32_t prod = state * 0x83DCD12DU;
  const std::uint32_t bsum = (prod & 255U) + ((prod >> 8U) & 255U) + ((prod >> 16U) & 255U) +
                             ((prod >> 24U) & 255U);
  const float h = static_cast<float>(1024U + bsum);
  const float k_inv = __half2float(__ushort_as_half(0x1eeeU));
  const float k_bias = __half2float(__ushort_as_half(0xc931U));
  const float cb = __half2float(__float2half_rn((h * k_inv) + k_bias));
  float val = cb * scale;

  if (a.w.scale_type != 0) {
    sh_vals[tid] = val;
    __syncthreads();
    for (std::uint32_t step = 1; step < group; step <<= 1U) {
      const std::uint32_t partner = tid ^ step;
      const float self = sh_vals[tid];
      const float other = sh_vals[partner];
      __syncthreads();
      sh_vals[tid] = (tid & step) == 0 ? (self + other) : (other - self);
      __syncthreads();
    }
    const auto* signs = reinterpret_cast<const std::uint16_t*>(a.w.scales);
    const float sgn = __half2float(__ushort_as_half(signs[(g * group) + tid]));
    val = sh_vals[tid] * rsqrtf(static_cast<float>(group)) * sgn;
  }
  out_row[tid] = val;
}

Status LaunchExl3RingRows(const Args& args, Stream stream) {
  const std::uint32_t group = args.w.group;
  if (group < 16U || group > 1024U || args.w.k % group != 0) {
    return std::unexpected("exl3.ring rows: unsupported ring group size");
  }
  const std::uint32_t groups = args.w.k / group;
  const std::size_t shmem = ((group * sizeof(std::uint16_t) + 15U) & ~15U) +
                            (args.w.scale_type != 0 ? group * sizeof(float) : 0U);
  Exl3RingRowsKernel<<<dim3(args.rows, groups), dim3(group), shmem,
                       static_cast<cudaStream_t>(stream)>>>(args);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return std::unexpected(std::string("exl3.ring rows launch failed: ") +
                           cudaGetErrorString(err));
  }
  return {};
}

constexpr DecoderKernels MakeExl3RingKernels() {
  DecoderKernels k{};
  k.by_template[static_cast<int>(Template::kRows)] = &LaunchExl3RingRows;
  return k;
}

constexpr DecoderKernels kExl3RingKernels = MakeExl3RingKernels();

}  // namespace

const DecoderKernels* Exl3RingKernels(DecoderId id) {
  return id == DecoderId::kExl3Ring ? &kExl3RingKernels : nullptr;
}

Launcher MixedGluLauncher(DecoderId gate, DecoderId up) {
  if (gate == DecoderId::kMxfp8Split && up == DecoderId::kBf16Dense) {
    return &LaunchVectorGlu<Mxfp8Split, Bf16Dense>;
  }
  if (gate == DecoderId::kMxfp8Atoms && up == DecoderId::kBf16Dense) {
    return &LaunchVectorGlu<Mxfp8Atoms, Bf16Dense>;
  }
  if (gate == DecoderId::kNvfp4Split && up == DecoderId::kQ8_0Blocks) {
    return &LaunchVectorGlu<Nvfp4Split, Q8_0Blocks>;
  }
  if (gate == DecoderId::kNvfp4Split && up == DecoderId::kBf16Dense) {
    return &LaunchVectorGlu<Nvfp4Split, Bf16Dense>;
  }
  if (gate == DecoderId::kMxfp4Split && up == DecoderId::kBf16Dense) {
    return &LaunchVectorGlu<Mxfp4Split, Bf16Dense>;
  }
  if (gate == DecoderId::kMxfp4Split && up == DecoderId::kQ8_0Blocks) {
    return &LaunchVectorGlu<Mxfp4Split, Q8_0Blocks>;
  }
  if (gate == DecoderId::kAffineSplit && up == DecoderId::kBf16Dense) {
    return &LaunchVectorGlu<AffineSplit, Bf16Dense>;
  }
  return nullptr;
}

}  // namespace llmp::kernels::decode
