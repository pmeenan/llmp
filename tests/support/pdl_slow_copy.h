// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Test-only kernels for programmatic dependent launch (PDL) ordering checks,
// launched with GGML's launcher (so with PDL wherever GGML uses it):
// - SlowPdlCopy, a producer that, as GGML's own kernels do, lets its
//   successor launch at once (launch_dependents first), then spins and only
//   then writes its output: a successor that reads that output before its own
//   dependency wait reads the old bytes;
// - EarlyPdlCopy, the positive control: a successor that reads its source
//   before its wait, so after a SlowPdlCopy into that source it must see the
//   old bytes whenever PDL lets it start early.
// A positive control passes both the same zeroed `gate` word: the reader
// counts its blocks in once their reads are done, and the producer writes
// as soon as one has (or its `cycles` ran out). Its result then shows
// whether PDL let the reader start early, not whether the reader happened to
// run within a spin that GPU time-slicing with other processes can use up
// (F72); a reader PDL holds back reads only the new bytes.

#ifndef LLMP_TESTS_SUPPORT_PDL_SLOW_COPY_H_
#define LLMP_TESTS_SUPPORT_PDL_SLOW_COPY_H_

#include <cstdint>
#include <expected>

#include "ggml.h"
#include "kernels/ggml/tensors.h"

namespace llmp::kernels::ggml {
class LaunchContext;
}

namespace llmp::test_support {

// Copies `src`'s bytes into `dst` (contiguous, as many bytes, a whole number
// of 4-byte words) after spinning `cycles` clock cycles, or until `gate` (a
// device word) is non-zero if sooner, on `launch`'s stream.
std::expected<void, kernels::ggml::KernelFailure> SlowPdlCopy(kernels::ggml::LaunchContext& launch,
                                                              const ggml_tensor* src,
                                                              ggml_tensor* dst,
                                                              std::uint64_t cycles,
                                                              const std::uint32_t* gate = nullptr);

// Copies `src`'s bytes into `dst` as above, reading them before its PDL wait
// (then adding each block's arrival to `gate`, if given) and writing them
// after it.
std::expected<void, kernels::ggml::KernelFailure> EarlyPdlCopy(kernels::ggml::LaunchContext& launch,
                                                               const ggml_tensor* src,
                                                               ggml_tensor* dst,
                                                               std::uint32_t* gate = nullptr);

}  // namespace llmp::test_support

#endif  // LLMP_TESTS_SUPPORT_PDL_SLOW_COPY_H_
