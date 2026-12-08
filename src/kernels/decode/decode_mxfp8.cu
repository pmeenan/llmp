// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Every template over MXFP8's decoders: split and CUTLASS's scale atoms.

#include "kernels/decode/decode_fp8_moe.h"
#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/sm86_kernels.h"
#include "kernels/decode/templates.cuh"

namespace llmp::kernels::decode {
namespace {

Status LaunchFp8ScaledVector(const Args& a, Stream stream) {
  if (auto r = TryLaunchFp8Sm86Vector(a, stream)) return *r;
  return LaunchVector<Fp8ScaledSplit>(a, stream);
}

Status LaunchFp8ScaledMatrix(const Args& a, Stream stream) {
  if (auto r = TryLaunchFp8Sm86Matrix(a, stream)) return *r;
  return LaunchMatrix<Fp8ScaledSplit, true>(a, stream);
}

constexpr DecoderKernels Fp8ScaledSplitKernels() {
  DecoderKernels k = KernelsOf<Fp8ScaledSplit>();
  k.by_template[static_cast<int>(Template::kVector)] = &LaunchFp8ScaledVector;
  k.by_template[static_cast<int>(Template::kMatrix)] = &LaunchFp8ScaledMatrix;
  k.by_template[static_cast<int>(Template::kGrouped)] = &LaunchFp8ScaledGrouped;
  k.by_template[static_cast<int>(Template::kGroupedGlu)] = &LaunchFp8ScaledGroupedGlu;
  k.by_template[static_cast<int>(Template::kGroupedCombine)] = &LaunchFp8ScaledGroupedCombine;
  return k;
}

constexpr DecoderKernels kSplit = KernelsOf<Mxfp8Split>();
constexpr DecoderKernels kAtoms = KernelsOf<Mxfp8Atoms>();
constexpr DecoderKernels kFp4Split = KernelsOf<Mxfp4Split>();
constexpr DecoderKernels kFp4Atoms = KernelsOf<Mxfp4Atoms>();
constexpr DecoderKernels kFp8ScaledSplit = Fp8ScaledSplitKernels();

}  // namespace

const DecoderKernels* Mxfp8Kernels(DecoderId id) {
  switch (id) {
    case DecoderId::kMxfp8Split:
      return &kSplit;
    case DecoderId::kMxfp8Atoms:
      return &kAtoms;
    case DecoderId::kMxfp4Split:
      return &kFp4Split;
    case DecoderId::kMxfp4Atoms:
      return &kFp4Atoms;
    case DecoderId::kFp8ScaledSplit:
      return &kFp8ScaledSplit;
    default:
      return nullptr;
  }
}

}  // namespace llmp::kernels::decode
