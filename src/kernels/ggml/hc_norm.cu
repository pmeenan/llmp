// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// The locked GGML arithmetic of dsv4-hc.cu's HC post and norm.cu's
// rms_norm_f32 over the flattened 16384 columns (its float4 variant, 1,024
// threads of four float4s each, rms_norm_order.cuh), followed by the F16
// rounding of convert.cu's F32-to-F16 conversion, which the cuBLAS product
// otherwise applies to the F32 normalized tensor (or, for F32 mixing
// weights, rms_norm's F32 output as it is).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <type_traits>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/hc_norm.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/legacy_row_geometry.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/rms_norm_order.cuh"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kThreads = kHcNormThreads;
constexpr int kPerThread = kHcNormPerThread;
static_assert(RmsNormOrderOf(kHcNormColumns, true).block == kThreads &&
              RmsNormOrderOf(kHcNormColumns, true).vpt * 4 == kPerThread &&
              RmsNormOrderOf(kHcNormColumns, true).vec);

// Value j of a thread: column 4 · (tid + (j / 4) · 1024) + j % 4, the
// float4 variant's (rms_norm_order.cuh).
__device__ __forceinline__ int ColumnOf(int tid, int j) {
  return (4 * (tid + ((j / 4) * kThreads))) + (j % 4);
}

// The float4 variant's per-thread sum of a thread's sixteen values.
__device__ __forceinline__ float SumOf(const float (&value)[kPerThread]) {
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < kPerThread / 4; ++k) {
    sum = RmsNormAdd4(sum, make_float4(value[(4 * k) + 0], value[(4 * k) + 1], value[(4 * k) + 2],
                                       value[(4 * k) + 3]));
  }
  return sum;
}

// Native rms_norm's reduction (the float4 variant's per-thread sums,
// block_reduce<SUM, 1024>, mean, rsqrt) and F32 scale * x: stored as is
// (T float, rms_norm's own output), or then RN F16 (T half).
template <typename T>
__device__ __forceinline__ void NormalizeTo(const float (&value)[kPerThread], float sum,
                                            float epsilon, T* out, int tid) {
  extern __shared__ float sums[];
  sum = block_reduce<block_reduce_method::SUM, kThreads>(sum, sums);
  const float scale = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.0f / 16384.0f), epsilon));
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const float y = __fmul_rn(scale, value[j]);
    if constexpr (std::is_same_v<T, half>) {
      out[ColumnOf(tid, j)] = __float2half_rn(y);
    } else {
      out[ColumnOf(tid, j)] = y;
    }
  }
}

template <typename T>
__global__ __launch_bounds__(kThreads) void HcNormF16Kernel(const float* x, T* normalized,
                                                            float epsilon) {
  const int tid = static_cast<int>(threadIdx.x);
  const auto row = static_cast<std::size_t>(blockIdx.x);
  x += row * 16384;
  normalized += row * 16384;
  float value[kPerThread];
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    value[j] = x[ColumnOf(tid, j)];
  }
  NormalizeTo(value, SumOf(value), epsilon, normalized, tid);
}

// With kExperts, x is formed here: the ordered six-slot reduction of
// dsv4_weighted_reduce.cu (one multiply, five ascending adds) plus the
// shared expert (the add), as their separate kernels compute it.
template <bool kExperts, typename T>
__global__ __launch_bounds__(kThreads) void HcPostNormF16Kernel(
    const float* __restrict__ x, const float* __restrict__ down, const float* __restrict__ route,
    const float* __restrict__ shared, const float* __restrict__ residual,
    const float* __restrict__ post, const float* __restrict__ comb, float* __restrict__ expanded,
    T* __restrict__ normalized, float epsilon) {
  const int tid = static_cast<int>(threadIdx.x);
  const auto row = static_cast<std::size_t>(blockIdx.x);
  residual += row * 16384;
  post += row * 4;
  comb += row * 16;
  expanded += row * 16384;
  normalized += row * 16384;
  float xs[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int feature = (4 * tid) + m;  // ColumnOf(tid, j) % 4096 for j % 4 == m
    if constexpr (kExperts) {
      const float* d = down + (row * 6 * 4096) + feature;
      const float* w = route + (row * 6);
      float s = __fmul_rn(d[0], w[0]);
#pragma unroll
      for (int slot = 1; slot < 6; ++slot) {
        s = __fadd_rn(s, __fmul_rn(d[slot * 4096], w[slot]));
      }
      xs[m] = __fadd_rn(s, shared[(row * 4096) + feature]);
    } else {
      xs[m] = x[(row * 4096) + feature];
    }
  }
  // Every operand is loaded once: the row's four post weights and sixteen
  // comb weights, and each of this thread's four features' four streams.
  float pw[4];
  float cw[16];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    pw[k] = post[k];
  }
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    cw[k] = comb[k];
  }
  float res[4][4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int source = 0; source < 4; ++source) {
      res[m][source] = residual[(4 * tid) + m + (source * 4096)];
    }
  }
  float value[kPerThread];
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int col = ColumnOf(tid, j);
    const int m = j % 4;
    const int destination = j / 4;  // col / 4096
    // The separate post producer's F32 value: its product, then the four
    // source-ordered FMAs (the screened HC-post/RMS fusion's order).
    float v = __fmul_rn(xs[m], pw[destination]);
#pragma unroll
    for (int source = 0; source < 4; ++source) {
      v = __fmaf_rn(res[m][source], cw[destination + (source * 4)], v);
    }
    value[j] = v;
    expanded[col] = v;
  }
  NormalizeTo(value, SumOf(value), epsilon, normalized, tid);
}

// The norm's rows as the kernels take them: half for F16, float for F32.
template <typename F>
void WithRows(ggml_tensor* norm, F&& launch) {
  if (norm->type == GGML_TYPE_F32) {
    launch(static_cast<float*>(norm->data));
  } else {
    launch(static_cast<half*>(norm->data));
  }
}

template <int kBlock, typename T>
__global__ __launch_bounds__(kBlock) void GenericHcNormF16Kernel(const float* __restrict__ x,
                                                                 T* __restrict__ normalized,
                                                                 std::size_t cols, std::size_t rows,
                                                                 float epsilon,
                                                                 RmsNormOrder order) {
  extern __shared__ float sums[];
  const auto tid = static_cast<std::size_t>(threadIdx.x);
  for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float* __restrict__ xr = x + (row * cols);
    T* __restrict__ nr = normalized + (row * cols);
    float sum = RmsNormPartial(xr, static_cast<std::int64_t>(cols), order, static_cast<int>(tid));
    sum = block_reduce<block_reduce_method::SUM, kBlock>(sum, sums);
    const float scale = RmsNormScale(sum, static_cast<std::int64_t>(cols), epsilon, order);
    for (std::size_t col = tid; col < cols; col += kBlock) {
      const float y = scale * xr[col];
      if constexpr (std::is_same_v<T, half>) {
        nr[col] = __float2half_rn(y);
      } else {
        nr[col] = y;
      }
    }
    if (row + gridDim.x < rows) {
      __syncthreads();
    }
  }
}

template <int kBlock, int kCols, typename T>
__global__ __launch_bounds__(kBlock) void HcPostNormRowsKernel(
    const float* __restrict__ x, const float* __restrict__ residual, const float* __restrict__ post,
    const float* __restrict__ comb, float* __restrict__ expanded, T* __restrict__ normalized,
    std::size_t width, std::size_t streams, std::size_t rows, float epsilon, RmsNormOrder order) {
  extern __shared__ float sums[];
  const auto tid = static_cast<std::size_t>(threadIdx.x);
  const std::size_t flat = width * streams;
  const std::size_t comb_stride = streams * streams;
  for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float* __restrict__ xr = x + (row * width);
    const float* __restrict__ rr = residual + (row * flat);
    const float* __restrict__ pr = post + (row * streams);
    const float* __restrict__ cr = comb + (row * comb_stride);
    float* __restrict__ er = expanded + (row * flat);
    T* __restrict__ nr = normalized + (row * flat);
    // The post's value of a column, written to the expanded streams; the
    // norm's sum in GGML's order over them (rms_norm_order.cuh).
    const auto post_value = [&](std::size_t col) {
      const std::size_t feature = col % width;
      const std::size_t destination = col / width;
      float v = xr[feature] * pr[destination];
      for (std::size_t source = 0; source < streams; ++source) {
        v += rr[feature + (source * width)] * cr[destination + (source * streams)];
      }
      er[col] = v;
      return v;
    };
    // Preserve GGML's virtual thread order. Each thread normalizes its
    // own columns, so only oversized rows have to reload the expanded output.
    float sum = 0.0f;
    float values[kCols == 0 ? 1 : kCols];
    if constexpr (kCols != 0) {
      if (order.vec) {
#pragma unroll
        for (int j = 0; j < kCols; j += 4) {
          const auto col = 4 * tid + j * kBlock;
          if (col < flat) {
#pragma unroll
            for (int i = 0; i < 4; ++i) values[j + i] = post_value(col + i);
            sum = RmsNormAdd4(sum,
                              make_float4(values[j], values[j + 1], values[j + 2], values[j + 3]));
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < kCols; ++j) {
          const auto col = tid + j * kBlock;
          if (col < flat) {
            values[j] = post_value(col);
            sum += values[j] * values[j];
          }
        }
      }
    } else {
      for (std::size_t col = tid; col < flat; col += kBlock) {
        const float v = post_value(col);
        sum += v * v;
      }
    }
    sum = block_reduce<block_reduce_method::SUM, kBlock>(sum, sums);
    const float scale = RmsNormScale(sum, static_cast<std::int64_t>(flat), epsilon, order);
    const auto store = [&](std::size_t col, float v) {
      if constexpr (std::is_same_v<T, half>) {
        nr[col] = __float2half_rn(scale * v);
      } else {
        nr[col] = scale * v;
      }
    };
    if constexpr (kCols != 0) {
#pragma unroll
      for (int j = 0; j < kCols; ++j) {
        const auto col = order.vec ? 4 * tid + (j / 4) * 4 * kBlock + j % 4 : tid + j * kBlock;
        if (col < flat) store(col, values[j]);
      }
    } else {
      for (std::size_t col = tid; col < flat; col += kBlock) store(col, er[col]);
    }
    if (row + gridDim.x < rows) {
      __syncthreads();
    }
  }
}

}  // namespace

std::expected<void, KernelFailure> RunDsv4HcNormF16(LaunchContext& launch, ggml_tensor* norm) {
  if (auto checked = CheckDsv4HcNormF16(norm); !checked) {
    return checked;
  }
  const auto* x = static_cast<const float*>(norm->src[0]->data);
  const auto cols = static_cast<std::size_t>(norm->src[0]->ne[0]);
  const auto rows = static_cast<std::size_t>(norm->ne[1]);
  const float epsilon = LlmpOpEps(norm);

  const bool legacy = cols == static_cast<std::size_t>(kHcNormColumns) && rows <= 65535 &&
                      detail::Aligned(norm, 16) && detail::Aligned(norm->src[0], 16);
  if (legacy) {
    return launch.Run(base::Bytes(0), [=](auto& context) {
      WithRows(norm, [&](auto* normalized) {
        HcNormF16Kernel<<<static_cast<unsigned>(rows), kThreads, 32 * sizeof(float),
                          context.stream()>>>(x, normalized, epsilon);
      });
      CUDA_CHECK(cudaGetLastError());
    });
  }

  const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(rows, 65535));
  const RmsNormOrder order =
      RmsNormOrderOf(static_cast<std::int64_t>(cols), detail::AlignedEverywhere(norm->src[0], 16));
  return launch.Run(base::Bytes(0), [=](auto& context) {
    WithRows(norm, [&](auto* normalized) {
      if (cols < 1024) {
        GenericHcNormF16Kernel<256><<<grid, 256, 32 * sizeof(float), context.stream()>>>(
            x, normalized, cols, rows, epsilon, order);
      } else {
        GenericHcNormF16Kernel<1024><<<grid, 1024, 32 * sizeof(float), context.stream()>>>(
            x, normalized, cols, rows, epsilon, order);
      }
    });
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunDsv4HcPostNormF16(LaunchContext& launch, ggml_tensor* post,
                                                        ggml_tensor* norm) {
  if (auto checked = CheckDsv4HcPostNormF16(post, norm); !checked) {
    return checked;
  }
  const auto* x = static_cast<const float*>(post->src[0]->data);
  const auto* residual = static_cast<const float*>(post->src[1]->data);
  const auto* weights = static_cast<const float*>(post->src[2]->data);
  const auto* comb = static_cast<const float*>(post->src[3]->data);
  auto* expanded = static_cast<float*>(post->data);
  const auto width = static_cast<std::size_t>(post->ne[0]);
  const auto streams = static_cast<std::size_t>(post->ne[1]);
  const auto flat = width * streams;
  const auto rows = static_cast<std::size_t>(post->ne[2]);
  const float epsilon = LlmpOpEps(norm);

  const bool legacy = width == static_cast<std::size_t>(kHcPostWidth) &&
                      streams == static_cast<std::size_t>(kHcPostStreams) && rows <= 65535 &&
                      detail::Aligned(norm, 16) && detail::Aligned(post, 16);
  if (legacy) {
    return launch.Run(base::Bytes(0), [=](auto& context) {
      WithRows(norm, [&](auto* normalized) {
        HcPostNormF16Kernel<false>
            <<<static_cast<unsigned>(rows), kThreads, 32 * sizeof(float), context.stream()>>>(
                x, nullptr, nullptr, nullptr, residual, weights, comb, expanded, normalized,
                epsilon);
      });
      CUDA_CHECK(cudaGetLastError());
    });
  }

  const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(rows, 65535));
  // The norm's input is the post's output, flattened.
  const RmsNormOrder order =
      RmsNormOrderOf(static_cast<std::int64_t>(flat), detail::AlignedEverywhere(post, 16));
  return launch.Run(base::Bytes(0), [=](auto& context) {
    WithRows(norm, [&](auto* normalized) {
      const auto run = [&]<int block, int cols>() {
        HcPostNormRowsKernel<block, cols><<<grid, block, 32 * sizeof(float), context.stream()>>>(
            x, residual, weights, comb, expanded, normalized, width, streams, rows, epsilon, order);
      };
      // Dispatch on the number of live values per thread, rounded up
      // to a compiled register capacity. Wider rows use the reload path.
      const auto columns = (flat + kThreads - 1) / kThreads;
      if (flat < kThreads) {
        run.template operator()<256, 4>();
      } else if (columns <= 4) {
        run.template operator()<1024, 4>();
      } else if (columns <= 16) {
        run.template operator()<1024, 16>();
      } else if (columns <= 20) {
        run.template operator()<1024, 20>();
      } else if (columns <= 32) {
        run.template operator()<1024, 32>();
      } else {
        run.template operator()<1024, 0>();
      }
    });
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunDsv4HcPostExpertsNormF16(LaunchContext& launch,
                                                               ggml_tensor* reduce,
                                                               ggml_tensor* add, ggml_tensor* post,
                                                               ggml_tensor* norm) {
  if (auto checked = CheckDsv4HcPostExpertsNormF16(reduce, add, post, norm); !checked) {
    return checked;
  }
  const ggml_tensor* shared_tensor = add->src[0] == reduce ? add->src[1] : add->src[0];
  const auto* down = static_cast<const float*>(reduce->src[0]->data);
  const auto* route = static_cast<const float*>(reduce->src[1]->data);
  const auto* shared = static_cast<const float*>(shared_tensor->data);
  const auto* residual = static_cast<const float*>(post->src[1]->data);
  const auto* weights = static_cast<const float*>(post->src[2]->data);
  const auto* comb = static_cast<const float*>(post->src[3]->data);
  auto* expanded = static_cast<float*>(post->data);
  const auto rows = static_cast<unsigned>(post->ne[2]);
  const float epsilon = LlmpOpEps(norm);
  return launch.Run(base::Bytes(0), [=](auto& context) {
    WithRows(norm, [&](auto* normalized) {
      HcPostNormF16Kernel<true><<<rows, kThreads, 32 * sizeof(float), context.stream()>>>(
          nullptr, down, route, shared, residual, weights, comb, expanded, normalized, epsilon);
    });
    CUDA_CHECK(cudaGetLastError());
  });
}

namespace {

__global__ void F16CopyKernel(const float4* __restrict__ x, half2* __restrict__ y, unsigned n4) {
  const unsigned i = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (i >= n4) {
    return;
  }
  const float4 v = x[i];
  // convert.cu's F32-to-F16 conversion, element by element (RN).
  y[(2 * i) + 0] = make_half2(__float2half(v.x), __float2half(v.y));
  y[(2 * i) + 1] = make_half2(__float2half(v.z), __float2half(v.w));
}

}  // namespace

std::expected<void, KernelFailure> RunDsv4F16Copy(LaunchContext& launch, ggml_tensor* copy) {
  if (auto checked = CheckDsv4F16Copy(copy); !checked) {
    return checked;
  }
  const auto* x = static_cast<const float4*>(copy->src[0]->data);
  auto* y = static_cast<half2*>(copy->data);
  const auto n4 = static_cast<unsigned>(ggml_nelements(copy) / 4);
  return launch.Run(base::Bytes(0), [=](auto& context) {
    F16CopyKernel<<<(n4 + 255) / 256, 256, 0, context.stream()>>>(x, y, n4);
    CUDA_CHECK(cudaGetLastError());
  });
}

}  // namespace llmp::kernels::ggml
