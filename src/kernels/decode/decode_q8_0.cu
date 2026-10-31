// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Every template over GGML's Q8_0 blocks.

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/templates.cuh"

namespace llmp::kernels::decode {
namespace {

constexpr DecoderKernels kQ8_0 = KernelsOf<Q8_0Blocks>();
constexpr DecoderKernels kQ8_1 = KernelsOf<Q8_1Blocks>();
constexpr DecoderKernels kQ8_K = KernelsOf<Q8_KBlocks>();

}  // namespace

const DecoderKernels* Q8_0Kernels(DecoderId id) {
  if (id == DecoderId::kQ8_0Blocks) return &kQ8_0;
  if (id == DecoderId::kQ8_1Blocks) return &kQ8_1;
  if (id == DecoderId::kQ8_KBlocks) return &kQ8_K;
  return nullptr;
}

}  // namespace llmp::kernels::decode
