// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_TESTS_SUPPORT_LEGACY_STREAM_H_
#define LLMP_TESTS_SUPPORT_LEGACY_STREAM_H_

#include <cuda_runtime.h>
#include <gtest/gtest.h>

namespace llmp::test_support {

// Waits for test setup queued on the legacy (NULL) stream. cudaMemset of device
// memory is asynchronous to the host, a cudaMemcpy from pageable memory may
// return once the source is staged and before its DMA lands, and a
// device-to-device cudaMemcpy does not wait at all. The provider's
// CU_STREAM_NON_BLOCKING streams never order against the legacy stream, so work
// launched there needs this wait first: otherwise it can read memory not yet
// written, or have its output overwritten after it ran (RE-089). Work launched
// on the legacy stream itself, or on a cudaStreamCreate stream, needs none.
inline void AwaitLegacySetup() { EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess); }

}  // namespace llmp::test_support

#endif  // LLMP_TESTS_SUPPORT_LEGACY_STREAM_H_
