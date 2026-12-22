// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// FITQ `packedrow` lookup gather kernel (Op::kGetRows) supporting full 256-value
// rings and short tail rings (e.g. Qwen4 FITQ 1.0 d = 128 PLE rows).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <expected>
#include <string>

#include "format/fitq.h"
#include "kernels/decode/decode_fitq.h"
#include "kernels/decode/decode_fitq_math.cuh"

namespace llmp::kernels::decode {
namespace {

__global__ void FitqPackedRowsKernel(std::uint8_t code_id, std::uint64_t d,
                                     std::uint64_t table_rows, std::uint64_t words_per_row,
                                     float unit, const std::uint32_t* __restrict__ streams,
                                     const __half* __restrict__ scale_f16,
                                     const std::int32_t* __restrict__ indices, std::uint64_t count,
                                     float* __restrict__ out, std::uint64_t out_stride) {
  const std::uint64_t out_row = blockIdx.x;
  if (out_row >= count) return;
  const std::int32_t raw_idx = indices[out_row];
  float* dst = out + out_row * out_stride;
  if (raw_idx < 0 || static_cast<std::uint64_t>(raw_idx) >= table_rows) {
    for (std::uint64_t c = threadIdx.x; c < d; c += blockDim.x) dst[c] = 0.0F;
    return;
  }
  const auto row = static_cast<std::uint64_t>(raw_idx);
  const fitq_dev::CodeMeta m = fitq_dev::kCodes[code_id];
  const float centre = static_cast<float>(m.centre_256) * (1.0F / 256.0F);
  const float s_row = __half2float(scale_f16[row]);
  const std::uint32_t* row_words = streams + row * words_per_row;

  const std::uint64_t full_rings = d / 256ULL;
  const std::uint64_t tail = d & 255ULL;
  const std::uint64_t full_steps = full_rings * 64ULL;
  const std::uint64_t tail_steps = tail / 4ULL;
  const std::uint64_t total_steps = full_steps + tail_steps;

  for (std::uint64_t gs = threadIdx.x; gs < total_steps; gs += blockDim.x) {
    std::uint32_t u8x4 = 0;
    if (gs < full_steps) {
      const std::uint64_t r = gs >> 6U;
      const auto step = static_cast<std::uint32_t>(gs & 63U);
      const std::uint32_t* ring_words = row_words + r * m.words_per_tile;
      fitq_dev::DispatchFitqTrellisCodeDev(code_id, [&](auto code_tag) {
        u8x4 = fitq_dev::DecodeTileStepU8x4<decltype(code_tag)::value>(ring_words, step);
      });
    } else {
      const auto step = static_cast<std::uint32_t>(gs - full_steps);
      const std::uint32_t* tail_words = row_words + full_rings * m.words_per_tile;
      u8x4 =
          fitq_dev::DecodeRingStepU8x4(m, tail_words, static_cast<std::uint32_t>(tail_steps), step);
    }
    const std::uint64_t col = gs * 4ULL;
#pragma unroll
    for (std::uint32_t v = 0; v < 4U; ++v) {
      const float q = static_cast<float>((u8x4 >> (8U * v)) & 0xFFU);
      dst[col + v] = ((q - centre) * unit) * s_row;
    }
  }
}

}  // namespace

Status RunFitqRows(const FitqRowsOperands& op, Stream stream) {
  if (op.count == 0) return {};
  if (!format::IsFitqTrellisCode(op.code) || op.d == 0 || (op.d & 31ULL) != 0ULL || !op.streams ||
      !op.scale_f16 || !op.indices || !op.out || op.out_stride < op.d) {
    return std::unexpected("FITQ packedrow gather invalid arguments");
  }
  const auto words_opt = format::FitqPackedRowWords(op.code, op.d);
  if (!words_opt) return std::unexpected("FITQ packedrow invalid words per row");
  const std::uint32_t threads = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(256ULL, std::max<std::uint64_t>(32ULL, op.d / 4ULL)));
  FitqPackedRowsKernel<<<static_cast<unsigned>(op.count), threads, 0,
                         static_cast<cudaStream_t>(stream)>>>(
      static_cast<std::uint8_t>(op.code), op.d, op.table_rows, *words_opt, op.unit,
      reinterpret_cast<const std::uint32_t*>(op.streams),
      reinterpret_cast<const __half*>(op.scale_f16), op.indices, op.count, op.out, op.out_stride);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return std::unexpected(cudaGetErrorString(err));
  return {};
}

}  // namespace llmp::kernels::decode