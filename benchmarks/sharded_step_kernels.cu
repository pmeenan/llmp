// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

#include <cstdint>
namespace {
__global__ void Product(const float* a, const float* b, float* y, unsigned k, unsigned m) {
  unsigned i = threadIdx.x;
  float v = 0;
  for (unsigned j = 0; j < k; ++j) v += a[i % m * k + j] * b[i / m * k + j];
  y[i] = v;
}
__global__ void Activation(const float* a, const float* b, float* y) {
  unsigned i = threadIdx.x;
  y[i] = b ? a[i] * b[i] : fmaxf(a[i], 0.F);
}
__global__ void Argmax(const float* a, int* y, unsigned k) {
  unsigned row = threadIdx.x;
  a += row * k;
  unsigned best = 0;
  for (unsigned j = 1; j < k; ++j)
    if (a[j] > a[best]) best = j;
  y[row] = static_cast<int>(best);
}
}  // namespace
bool ShardKernel(void* stream, bool product, bool argmax, std::uint64_t lhs, std::uint64_t rhs,
                 std::uint64_t out, unsigned count, unsigned k, unsigned m) {
  auto s = static_cast<cudaStream_t>(stream);
  auto* a = reinterpret_cast<const float*>(lhs);
  auto* b = reinterpret_cast<const float*>(rhs);
  auto* y = reinterpret_cast<float*>(out);
  if (product)
    Product<<<1, count, 0, s>>>(a, b, y, k, m);
  else if (argmax)
    Argmax<<<1, count, 0, s>>>(a, reinterpret_cast<int*>(out), k);
  else
    Activation<<<1, count, 0, s>>>(a, b, y);
  return cudaPeekAtLastError() == cudaSuccess;
}
