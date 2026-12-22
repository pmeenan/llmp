// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Capability-gated SelectedSource for TFQ6 (`tfq6` / `tfq6_tiles`) matrix
// products and routed MoE experts, dispatching to LaunchTfq6MatMul /
// LaunchTfq6MoeForward (kDp4a, kInt8Mma | kBf16Mma, or portable A16 fallback).

#ifndef LLMP_KERNELS_DECODE_SELECTED_TFQ6_H_
#define LLMP_KERNELS_DECODE_SELECTED_TFQ6_H_

#include <expected>
#include <memory>
#include <string>

#include "kernels/common/selected_operation.h"

namespace llmp::kernels::decode {

std::expected<std::shared_ptr<const SelectedSource>, std::string> Tfq6SelectedSource();

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_SELECTED_TFQ6_H_
