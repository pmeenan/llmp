// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Pre-Blackwell (sm_80..89) high-bandwidth software NVFP4 and pre-Ada
// (sm_80..88) software E4M3 FP8 decode and Tensor-Core prefill kernels.

#ifndef LLMP_KERNELS_DECODE_SM86_KERNELS_H_
#define LLMP_KERNELS_DECODE_SM86_KERNELS_H_

#include <optional>

#include "kernels/decode/launch.h"

namespace llmp::kernels::decode {

// Returns a Status if the sm_80..89 software NVFP4 GEMV handled the launch,
// or std::nullopt to fall through to the generic template launcher.
std::optional<Status> TryLaunchNvfp4Sm86Vector(const Args& a, bool atoms, Stream stream);

// Returns a Status if the sm_80..89 software NVFP4 fused Gate+Up GLU GEMV
// handled the launch, or std::nullopt to fall through.
std::optional<Status> TryLaunchNvfp4Sm86VectorGlu(const Args& a, bool atoms, Stream stream);

// Returns a Status if the sm_80..99 packed-INT8 (2xE2M1) Tensor-Core
// DensePipe handled the NVFP4 prefill launch, or std::nullopt to fall through.
std::optional<Status> TryLaunchNvfp4Sm86Int8Pipe(const Args& a, bool atoms, Stream stream);

// Returns a Status if the sm_80..99 packed-INT8 (2xE2M1) Tensor-Core
// DensePipe fused Gate+Up SwiGLU handled the NVFP4 prefill launch.
std::optional<Status> TryLaunchNvfp4Sm86Int8PipeGlu(const Args& a, bool atoms, Stream stream);

// Returns a Status if the kBf16Mma && !kHwFp4 exact BF16-A / BF16-W MMA
// DensePipe handled the NVFP4 prefill launch, or std::nullopt to fall through.
std::optional<Status> TryLaunchNvfp4Bf16Pipe(const Args& a, bool atoms, Stream stream);

// Returns a Status if the kBf16Mma && !kHwFp4 exact BF16-A / BF16-W MMA
// DensePipe fused Gate+Up GLU handled the NVFP4 prefill launch.
std::optional<Status> TryLaunchNvfp4Bf16PipeGlu(const Args& a, bool atoms, Stream stream);

// Returns a Status if the sm_80..88 software E4M3 GEMV handled the launch,
// or std::nullopt to fall through to the generic template launcher.
std::optional<Status> TryLaunchFp8Sm86Vector(const Args& a, Stream stream);

// Returns a Status if the sm_80..88 software E4M3 fused Gate+Up GLU GEMV
// handled the launch, or std::nullopt to fall through.
std::optional<Status> TryLaunchFp8Sm86VectorGlu(const Args& a, Stream stream);

// Returns a Status if the sm_80..88 software E4M3 128x128x64 cp.async
// Tensor-Core DensePipe handled the launch, or std::nullopt to fall through.
std::optional<Status> TryLaunchFp8Sm86Matrix(const Args& a, Stream stream);

// Returns a Status if the sm_80..88 pre-converted FP16-A + cp.async E4M3
// Tensor-Core DensePipe handled the DequantGemm launch, or std::nullopt.
std::optional<Status> TryLaunchFp8Sm86DequantGemm(const Args& a, Stream stream);

// Returns a Status if the sm_80..88 fused Gate+Up SwiGLU E4M3 Tensor-Core
// DensePipe handled the DequantGemmGlu launch, or std::nullopt.
std::optional<Status> TryLaunchFp8Sm86DequantGemmGlu(const Args& a, Stream stream);

// Returns true if the loaded CUDA binary/PTX image for the native FP8 m16n8k32
// kernels was compiled for sm_89+ (so the kernel body is not compiled out).
bool Fp8MmaImageSupported();

// Returns a Status if the kHwFp8 (sm_89+) non-TMA native FP8 m16n8k32
// Tensor-Core DensePipe handled the declared-W8A8 DequantGemm launch.
std::optional<Status> TryLaunchFp8MmaDequantGemm(const Args& a, Stream stream);

// Returns a Status if the kHwFp8 (sm_89+) non-TMA native FP8 m16n8k32 fused
// Gate+Up SwiGLU Tensor-Core DensePipe handled the declared-W8A8 launch.
std::optional<Status> TryLaunchFp8MmaDequantGemmGlu(const Args& a, Stream stream);

// Returns a Status if the sm_80..89 INT8 (m16n8k32) 4-bit affine Tensor-Core
// DensePipe handled the AWQ/GPTQ/MLX prefill launch, or std::nullopt to fall through.
std::optional<Status> TryLaunchAffineSm86Int8Pipe(const Args& a, Stream stream);

// Returns true if the sm_80..89 register-direct m16n8k16 BF16 Tensor-Core small-M
// (M=2..8) kernel handled the MLX BF16-offset 4-bit affine launch (plain or GLU).
bool TryLaunchAffineBf16OffsetSm86SmallMMma(const Args& a, bool glu, Stream stream);

// Returns true if the sm_80..89 register-direct m16n8k16 BF16 Tensor-Core small-M
// (M=2..8) multi-projection kernel handled the MLX BF16-offset 4-bit affine launch.
bool TryLaunchAffineBf16OffsetSm86SmallMMmaMulti(const MultiArgs& a, Stream stream);

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_SM86_KERNELS_H_
