// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The approved reconstruction pins (measured on GB10) and their planner
// facts, for a device MeasuredTuningDevice admits (packed_tuning.h). This is
// host code in every profile; it owns no CUDA handle and runs no kernel.
#ifndef LLMP_KERNELS_EXL3_RECONSTRUCTION_TUNING_H_
#define LLMP_KERNELS_EXL3_RECONSTRUCTION_TUNING_H_
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "execution/registry.h"
#include "kernels/exl3/validate.h"

namespace llmp::kernels::exl3 {
// All slices of exactly this full matrix, including the output type and
// pitch; refuses an incomplete pin set or another shape. The caller has
// established the device takes the pins (MeasuredTuningDevice). The launcher
// still checks the loaded cuBLAS version and each algorithm.
std::expected<std::vector<LtAlgorithm>, std::string> ReconstructionPins(format::Codebook codebook,
                                                                        int rows, int k, int n,
                                                                        Output output);
// ReconstructionPins for a device of `arch` with `sms` SMs; refuses a device
// MeasuredTuningDevice does not admit.
std::expected<std::vector<LtAlgorithm>, std::string> ReconstructionAlgorithms(
    format::Codebook codebook, std::uint32_t arch, int sms, int rows, int k, int n, Output output);
// Supplies DeviceFacts.tuned. No fact is published for an unpinned type,
// partial slice or device; strings point to static storage.
std::vector<execution::TunedShape> ReconstructionTuning(std::uint32_t arch, int sms);
}  // namespace llmp::kernels::exl3
#endif  // LLMP_KERNELS_EXL3_RECONSTRUCTION_TUNING_H_
