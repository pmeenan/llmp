// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_CUDA_CUDA_COLLECTIVE_H_
#define LLMP_CUDA_CUDA_COLLECTIVE_H_
#include "providers/collective_ring.h"
namespace llmp::providers {
struct CollectiveTile {
  CollectiveRing* h;
  CollectiveCall call;
  uint64_t offset, bytes, total, stride, ordinal;
  unsigned rank;
};
}  // namespace llmp::providers
#endif
