// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A CUDA device's features by the central capability probe
// (execution::FeaturesForArch), for launch-time choices: never its number.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "execution/registry.h"

namespace llmp::kernels::device {

// Whether device `dev` has every execution::DeviceFeature bit in `needs`; an
// unreadable device has none.
inline bool HasFeatures(int dev, std::uint32_t needs) {
  int major = 0;
  int minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return (execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor)) & needs) ==
         needs;
}

// Whether device `dev` supports programmatic dependent launch. Whether a
// kernel's image has it (binary and PTX version 90 or later) is the
// caller's further check.
inline bool SupportsPdl(int dev) { return HasFeatures(dev, execution::kPdl); }

// Whether device `dev` is of the measured integrated profile
// (execution::IntegratedBlockScaledProfile): its probed features and its
// integrated attribute; an unreadable device is not.
inline bool IntegratedBlockScaledDevice(int dev) {
  int major = 0;
  int minor = 0;
  int integrated = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return execution::IntegratedBlockScaledProfile(static_cast<std::uint32_t>((major * 10) + minor),
                                                 integrated != 0);
}

}  // namespace llmp::kernels::device
