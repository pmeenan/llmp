// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// What the launch context needs from ggml_support.cu, llmpalooza's definitions
// of the ggml-cuda.cu symbols GGML's launchers use. Internal to this module.

#ifndef LLMP_KERNELS_GGML_GGML_SUPPORT_H_
#define LLMP_KERNELS_GGML_GGML_SUPPORT_H_

#include <optional>
#include <string>

struct cublasContext;
struct ggml_backend_cuda_context;

// IntegratedBlockScaledDevice for GGML's own sources: patch 0026's
// launch_fattn keys upstream's GB10 test on it.
bool ggml_llmp_measured_profile(int device);

namespace llmp::kernels::ggml::internal {

// The first CUDA failure GGML recorded on this thread since the last call,
// if any; taking it clears it.
std::optional<std::string> TakeCudaError();
// IntegratedBlockScaledProfile (execution/registry.h) for a device of the table,
// with its integrated attribute queried once. GGML's own
// cuda_device_info::integrated is forced false (as upstream does), so it
// cannot answer this.
bool IntegratedBlockScaledDevice(int device);
// Whether a failure is recorded and not yet taken.
bool CudaErrorPending();

// The cuBLAS handle GGML's call sites take from the context
// (ggml_backend_cuda_context::cublas_handle), or null if none was lent
// (where upstream would create one); and whether the context holds a
// cuBLAS workspace of its own. For tests.
cublasContext* CublasHandleOf(ggml_backend_cuda_context& context);
bool HoldsCublasWorkspace(const ggml_backend_cuda_context& context);

}  // namespace llmp::kernels::ggml::internal

#endif  // LLMP_KERNELS_GGML_GGML_SUPPORT_H_
