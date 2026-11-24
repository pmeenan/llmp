// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_KERNELS_EXL3_POINTER_TABLE_H_
#define LLMP_KERNELS_EXL3_POINTER_TABLE_H_

#include <cstdint>
#include <expected>
#include <span>

#include "kernels/exl3/validate.h"

namespace llmp::kernels::exl3 {

std::expected<void, KernelFailure> LaunchWritePointerTable(
    void* stream, std::uint64_t dst_device_ptr, std::span<const std::uint64_t> words) noexcept;

std::expected<void, KernelFailure> LaunchPrepareSiblingTables(void* stream,
                                                              const SiblingLinearOperands& operands,
                                                              const SiblingPlan& plan) noexcept;

std::expected<void, KernelFailure> LaunchPrepareRoutedLinear(
    void* stream, const RoutedLinearOperands& operands) noexcept;

// The fused MoE's preparation (MoeCoopOperands), zeroing `counters` ints at ctr.
std::expected<void, KernelFailure> LaunchPrepareMoeCoop(void* stream,
                                                        const MoeCoopOperands& operands,
                                                        std::uint32_t counters) noexcept;

// The fused prefill MoE's preparation (MoeFusedOperands): the routing (one
// block: counts, first slots, the stable expert-sorted rows and every
// assignment's slot), the pointer tables and the F16 input.
std::expected<void, KernelFailure> LaunchPrepareMoeFused(void* stream,
                                                         const MoeFusedOperands& operands) noexcept;

}  // namespace llmp::kernels::exl3

#endif  // LLMP_KERNELS_EXL3_POINTER_TABLE_H_
