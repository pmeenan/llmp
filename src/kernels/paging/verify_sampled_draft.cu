// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// VerifySampledDraftRows (paging.h): parallel GPU speculative rejection
// verification over SampledVerifyRowDesc rows (one cluster/block per row).

#include <cuda_runtime.h>

#include <cstdint>

#include "kernels/device/sample_rows.cuh"
#include "kernels/paging/paging.h"

namespace llmp::kernels::paging {

bool VerifySampledDraftRows(const SampledVerifyRowDesc* descs, std::uint32_t count, void* stream) {
  if (count == 0) {
    return true;
  }
  if (descs == nullptr) {
    return false;
  }
  const cudaError_t err = device::LaunchVerifySampledDraftRows(static_cast<cudaStream_t>(stream),
                                                               count, descs);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

}  // namespace llmp::kernels::paging
