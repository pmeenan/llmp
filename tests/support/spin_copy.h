// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A test-only kernel that holds the device for a while before it reads:
// it spins about `cycles` GPU clocks, then copies `words` 32-bit words
// between two device addresses, on the CUDA runtime's legacy default
// stream. Tests use it to change VMM mappings while work is in flight.

#ifndef LLMP_TESTS_SUPPORT_SPIN_COPY_H_
#define LLMP_TESTS_SUPPORT_SPIN_COPY_H_

#include <cstddef>
#include <cstdint>

namespace llmp::test_support {

// False if the launch failed.
bool LaunchSpinCopy(std::uint64_t from, std::uint64_t to, std::size_t words, std::uint64_t cycles);
// Whether the default stream still has work in flight.
bool DeviceBusy();
// Waits for the device; false on an error.
bool WaitDevice();

}  // namespace llmp::test_support

#endif  // LLMP_TESTS_SUPPORT_SPIN_COPY_H_
